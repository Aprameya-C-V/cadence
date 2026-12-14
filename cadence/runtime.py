import asyncio
import base64
import json
import re
import time
from collections import deque

import numpy as np

from .bargein import should_ignore, should_interrupt
from .booking import parse_details
from .providers import SYSTEM, clock
from .speech import Listener
from .tuner import Choice, Tuner
from .turns import Endpoint, Playback

CASCADE_FRONTS = ("raw", "wiener")
# Replies are synthesized sentence-first so playback can start on the first
# sentence. A 60-character variant was measured and reverted: it did not move
# first audio because the first sentence is the chunk either way.
SPEECH_CHUNK = 120
SPEECH_CHUNK_PATTERN = rf".{{1,{SPEECH_CHUNK}}}?(?:[.!?]\s+|$)|.{{1,{SPEECH_CHUNK}}}(?:\s+|$)"


def _slot_count(text):
    fields = parse_details(text or "", lexicon=True)
    return sum(fields.get(key) is not None for key in ("destination", "day", "passengers"))


def choose_transcript(raw, raw_conf, alternative, alternative_conf):
    """Pick the transcript that fills more booking slots, then the more confident.

    Ties stay with the unprocessed audio. No ground truth or expected answer is
    used; the decision only looks at the two transcripts and their token scores.
    """
    if not alternative:
        return raw, CASCADE_FRONTS[0], {"reason": "alternative empty"}
    raw_key = (_slot_count(raw), raw_conf)
    alternative_key = (_slot_count(alternative), alternative_conf)
    if alternative_key > raw_key:
        return (
            alternative,
            CASCADE_FRONTS[1],
            {
                "reason": "more slots or higher confidence",
                "raw_slots": _slot_count(raw),
                "alternative_slots": _slot_count(alternative),
            },
        )
    return raw, CASCADE_FRONTS[0], {"reason": "tie stays with unprocessed audio"}


def phrases(text):
    """Split a reply for synthesis. The pieces concatenate back to ``text``.

    First audio waits for the first piece, so an opening clause of a long first
    sentence is synthesized on its own.
    """
    pieces = re.findall(SPEECH_CHUNK_PATTERN, text, re.DOTALL)
    if pieces and (clause := re.match(r"[^,;:]{18,}?[,;:]\s+(?=.{18})", pieces[0])):
        pieces[0:1] = [clause.group(), pieces[0][clause.end() :]]
    return pieces


def wants_time(text):
    return bool(
        re.search(
            r"\b(what time|time is it|current time|tell me the time|today.s date)\b",
            text.lower(),
        )
    )


class Session:
    def __init__(
        self,
        speech,
        brain,
        emit,
        strategy="adaptive",
        speculate=False,
        voice=0,
        tune=False,
        booking=False,
        fault=False,
        dsp="raw",
        lexicon=True,
        echo=True,
    ):
        self.speech, self.brain, self.emit = speech, brain, emit
        self.prosody = strategy == "prosody"
        self.endpoint = Endpoint(
            "adaptive" if strategy in ("prosody", "learned", "fused") else strategy
        )
        self.learned = None
        if strategy == "learned":
            from .eot_model import LearnedEndpoint

            self.learned = LearnedEndpoint()
        if strategy == "fused":
            from .eot_model import FusedEndpoint

            self.learned = FusedEndpoint()
        self.asked = False
        self.saying = ""
        self.held = False
        from .acoustics import Acoustics

        self.cascade = dsp == "cascade"
        if self.cascade:
            self.fronts = [Acoustics(mode) for mode in CASCADE_FRONTS]
            self.acoustics = self.fronts[0]
        else:
            self.fronts = None
            self.acoustics = Acoustics(dsp)
        self.booking = None
        if booking:
            from .booking import Booking

            self.booking = Booking(fault=fault, lexicon=lexicon, echo=echo)
            speculate = False
        self.playback = Playback()
        self.history = deque(maxlen=5)
        self.speculate = speculate
        self.voice = voice
        self.tuner = Tuner(Choice(strategy, speculate)) if tune else None
        self.tuning = tune
        self.turn = 0
        self.pending = None
        self.reply = None
        self.active = False
        self.partial = ""
        self.last_seq = -1
        self.acked = -1
        self.done = False

    def messages(self, text):
        messages = [{"role": "system", "content": SYSTEM}]
        for turn, user in self.history:
            if heard := self.playback.heard(turn):
                messages.extend(
                    [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": heard},
                    ]
                )
        return messages + [{"role": "user", "content": text}]

    async def cancel_draft(self):
        if self.pending:
            _, task = self.pending
            self.pending = None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await self.emit("discarded")

    async def interrupt(self):
        if self.active:
            self.active = self.held = False
            if self.booking:
                self.booking.interrupt()
            if self.tuner and self.tuning:
                self.tuner.pending = None
            if self.reply:
                self.reply.cancel()
            await self.emit(
                "interrupt", turn=self.turn, text=self.playback.interrupt(self.turn)
            )
            if self.reply:
                await asyncio.gather(self.reply, return_exceptions=True)

    async def commit(self, text, risk=False):
        await self.interrupt()
        self.turn += 1
        self.last_seq = self.acked = -1
        self.done = False
        self.active = True
        await self.emit("user", turn=self.turn, text=text)
        draft = None
        if self.pending and self.pending[0] == text:
            _, draft = self.pending
            self.pending = None
            await self.emit("accepted")
        else:
            await self.cancel_draft()
        messages = self.messages(text)
        self.history.append((self.turn, text))
        self.reply = asyncio.create_task(self.respond(text, messages, draft, risk))

    async def respond(self, text, messages, draft, risk=False):
        try:
            async with asyncio.timeout(35):
                start = time.monotonic()
                if self.booking:
                    result = self.booking.handle(text, risk=risk)
                    await self.emit(
                        "tool",
                        text="Reservation",
                        state=self.booking.state(),
                        risk=risk,
                    )
                elif self.tuner and (
                    self.tuning
                    or text.lower().strip(" .?!")
                    in ("tune", "undo", "roll back", "current settings", "confirm")
                ):
                    self.tuning = True
                    revision = self.tuner.revision
                    if text.lower().strip(" .?!") in (
                        "resume",
                        "resume conversation",
                        "exit",
                    ):
                        self.tuning = False
                        self.tuner.pending = None
                        result = "Conversation resumed."
                    else:
                        result = self.tuner.handle(text)
                    if self.tuner.revision != revision:
                        self.endpoint = Endpoint(self.tuner.current.strategy)
                        self.speculate = self.tuner.current.speculate
                    await self.emit(
                        "tool",
                        text="Replay analysis",
                        state=self.tuner.status(),
                        tuning=self.tuning,
                    )
                elif wants_time(text):
                    await self.emit("tool", text="Clock · Asia/Kolkata")
                    result = await clock()
                else:
                    result = await (draft or self.brain.answer(messages))
                self.asked = "?" in result
                if not result.strip():
                    raise ValueError("Empty response")
                await self.emit(
                    "agent",
                    text=result,
                    turn=self.turn,
                    ms=round((time.monotonic() - start) * 1000),
                )
                self.saying = result
                for seq, phrase in enumerate(phrases(result)):
                    start = time.monotonic()
                    pcm, rate = await asyncio.to_thread(
                        self.speech.synth, phrase, self.voice
                    )
                    if not pcm:
                        raise ValueError("No speech")
                    self.last_seq = seq
                    self.playback.sent(self.turn, seq, phrase)
                    await self.emit(
                        "audio",
                        turn=self.turn,
                        seq=seq,
                        rate=rate,
                        ms=round((time.monotonic() - start) * 1000),
                        data=base64.b64encode(pcm).decode(),
                    )
                self.done = True
                if self.acked == self.last_seq:
                    await self.finish_playback()
                await self.emit("complete", turn=self.turn)
        except Exception as exc:  # noqa: BLE001 - isolate provider failures per session
            if self.tuner:
                self.tuner.pending = None
            await self.emit("error", text=f"Response failed ({type(exc).__name__})")
            self.active = False

    async def finish_playback(self):
        self.active = False
        if self.booking:
            self.booking.ack()
            await self.emit("receipt", state=self.booking.state())

    async def feed(self, listeners, data):
        listener = listeners[0]
        pause = listener.silence
        if self.cascade:
            processed, metrics = self.fronts[0].process(data)
            alternative, _ = self.fronts[1].process(data)
            active, text = await asyncio.to_thread(listener.feed, processed)
            await asyncio.to_thread(listeners[1].feed, alternative)
        else:
            processed, metrics = self.acoustics.process(data)
            active, text = await asyncio.to_thread(listener.feed, processed)
        if self.learned:
            samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
            self.learned.accept(samples, active)
        if active:
            self.acoustics.features.append(metrics)
            if self.active:
                self.acoustics.overlap = True
        if self.acoustics.frame % 6 == 0:
            await self.emit("signal", metrics=metrics, speech=bool(active))
        if active and pause and listener.voiced > 32:
            self.endpoint.observe_pause(pause)
            if self.learned:
                self.learned.resumed(pause)
        if self.pending and (active or self.pending[0] != text):
            await self.cancel_draft()
        if text and text != self.partial:
            self.partial = text
            await self.emit("partial", text=text)
        # Pause playback as soon as speech starts; decide what it was afterwards.
        if self.active and active and listener.voiced >= 128 and not self.held:
            self.held = True
            await self.emit("hold")
        if (
            self.held
            and self.active
            and listener.silence >= 300
            # The long silence is a safety net: never leave playback paused.
            and (listener.silence >= 900 or should_ignore(text, listener.voiced, self.saying))
        ):
            self.held = False
            await self.emit("resume")
        if (
            self.active
            and active
            and listener.voiced >= 160
            and should_interrupt(text, listener.voiced, self.saying)
        ):
            await self.interrupt()
        if listener.voiced:
            delay = self.endpoint.delay_ms(text)
            if self.prosody:
                delay = max(160, delay + self.acoustics.adjustment())
            if self.learned:
                delay = await asyncio.to_thread(
                    self.learned.delay_ms, text, listener.silence, self.asked
                )
            if (
                self.speculate
                and not self.active
                and not self.tuning
                and not self.pending
                and text
                and not wants_time(text)
                and 160 <= listener.silence < delay
            ):
                self.pending = (
                    text,
                    asyncio.create_task(self.brain.answer(self.messages(text))),
                )
                await self.emit("speculating")
            if listener.silence >= delay or listener.frames >= 900:
                started = time.monotonic()
                voiced = listener.voiced
                if self.cascade:
                    raw, raw_confidence = await asyncio.to_thread(
                        listener.finish_scored
                    )
                    alternative, alternative_confidence = await asyncio.to_thread(
                        listeners[1].finish_scored
                    )
                    final, chosen, detail = choose_transcript(
                        raw, raw_confidence, alternative, alternative_confidence
                    )
                    await self.emit(
                        "dsp",
                        chosen=chosen,
                        reason=detail.get("reason"),
                        raw=raw,
                        alternative=alternative,
                        raw_confidence=round(raw_confidence, 3),
                        alternative_confidence=round(alternative_confidence, 3),
                        decision_ms=round((time.monotonic() - started) * 1000),
                    )
                else:
                    final = await asyncio.to_thread(listener.finish)
                self.partial = ""
                risk = self.acoustics.risk
                overlap = self.acoustics.overlap
                self.acoustics.reset()
                if self.learned:
                    self.learned.reset()
                await self.emit("endpoint", ms=delay, risk=risk, overlap=overlap)
                if final and not (
                    self.active and should_ignore(final, voiced, self.saying)
                ):
                    await self.commit(
                        final,
                        risk=risk
                        or (
                            overlap
                            and final
                            in ("confirm", "yes", "book it", "confirm booking")
                        ),
                    )
                else:
                    await self.cancel_draft()
                    if self.held:
                        self.held = False
                        await self.emit("resume")
                    await self.emit("ignored")
        elif listener.frames > 300:
            listener.reset()
            if self.learned:
                self.learned.reset()

    async def run(self, ws):
        listeners = [
            await asyncio.to_thread(Listener, self.speech)
            for _ in (CASCADE_FRONTS if self.cascade else ("raw",))
        ]
        await self.emit("ready", context="phrase")
        try:
            while True:
                event = await ws.receive()
                if event["type"] == "websocket.disconnect":
                    return
                if data := event.get("bytes"):
                    if len(data) != 1024:
                        raise ValueError("Expected 512 samples")
                    await self.feed(listeners, data)
                elif raw := event.get("text"):
                    if len(raw) > 2048:
                        raise ValueError("Too long")
                    msg = json.loads(raw)
                    if (
                        msg["type"] == "ack"
                        and msg["turn"] == self.turn
                        and self.active
                    ):
                        seq = msg["seq"]
                        if type(seq) is int and self.acked < seq <= self.last_seq:
                            self.acked = seq
                            self.playback.ack(self.turn, seq)
                            await self.emit(
                                "played",
                                turn=self.turn,
                                text=self.playback.heard(self.turn),
                            )
                            if self.done and seq == self.last_seq:
                                await self.finish_playback()
                    elif msg["type"] == "interrupt":
                        await self.interrupt()
                    elif (
                        msg["type"] == "text"
                        and isinstance(msg.get("text"), str)
                        and msg["text"].strip()
                    ):
                        await self.cancel_draft()
                        await self.commit(msg["text"].strip()[:320])
        finally:
            if self.reply:
                self.reply.cancel()
                await asyncio.gather(self.reply, return_exceptions=True)
            await self.cancel_draft()
            if self.booking:
                self.booking.close()
