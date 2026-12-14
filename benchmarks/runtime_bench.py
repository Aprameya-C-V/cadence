"""Cadence Runtime Bench: conversational scenarios through the real Session.

Audio is generated speech with exact known timing, fed to ``cadence.runtime``
in 32 ms frames. Turn-taking results are in audio time (frames fed), so they do
not depend on how fast this machine is. The response-latency and concurrency
scenarios feed audio at real-time pace and use the clock, with the local Qwen
and Kokoro models.

Run:  uv run --no-sync python -m benchmarks.runtime_bench
Output: results/runtime.json
"""

from __future__ import annotations

import asyncio
import json
import resource
import time
from pathlib import Path

import numpy as np

from benchmarks.corpus import prompts
from benchmarks.stress import make_noise, scale_to_snr
from cadence.providers import Local
from cadence.runtime import Session
from cadence.speech import Listener, Speech

OUT = Path("results/runtime.json")
SR = 16000
FRAME = 512
# Real-time turns per configuration in the response latency scenario.
TURNS = 8
STRATEGIES = ("fixed", "vad", "adaptive", "learned")
REPLY = (
    "Here is a longer answer so that there is time to interrupt. "
    "It keeps going with a second sentence about the weather. "
    "And a third sentence that rounds the whole thing off nicely."
)


class Scripted:
    """A deterministic provider: fixed text, or a failure."""

    def __init__(self, reply=REPLY, fail=None):
        self.reply, self.fail = reply, fail

    async def answer(self, messages):
        if self.fail == "error":
            raise ConnectionError("provider down")
        if self.fail == "hang":
            await asyncio.sleep(3600)
        return self.reply


def render(speech: Speech, text: str, voice: int = 0) -> np.ndarray:
    """Synthesize at 16 kHz and trim to the audible span."""
    pcm, rate = speech.synth(text, voice)
    source = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    x = np.interp(
        np.arange(0, len(source), rate / SR), np.arange(len(source)), source
    ).astype(np.float32)
    loud = np.flatnonzero(np.abs(x) > 0.02)
    return x[loud[0] : loud[-1] + 1]


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), np.float32)


def frames(x: np.ndarray):
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    for start in range(0, len(pcm), FRAME):
        chunk = pcm[start : start + FRAME]
        yield np.pad(chunk, (0, FRAME - len(chunk))).tobytes()


class Run:
    """One session plus the audio clock at which each event happened."""

    def __init__(self, speech, brain, strategy="adaptive", speculate=False):
        self.events = []
        self.fed = 0.0
        self.session = Session(speech, brain, self.emit, strategy, speculate)
        self.speech = speech
        self.listeners = None

    async def emit(self, kind, **args):
        args.pop("data", None)
        self.events.append(
            {"type": kind, "audio_s": self.fed, "clock": time.monotonic(), **args}
        )

    async def feed(self, x, realtime=False):
        if self.listeners is None:
            self.listeners = [Listener(self.speech)]
        start = time.monotonic()
        for i, frame in enumerate(frames(x)):
            self.fed += FRAME / SR
            await self.session.feed(self.listeners, frame)
            if realtime:
                due = start + (i + 1) * FRAME / SR
                await asyncio.sleep(max(0, due - time.monotonic()))

    def first(self, kind, after=0.0):
        return next(
            (e for e in self.events if e["type"] == kind and e["audio_s"] >= after),
            None,
        )

    async def close(self):
        if self.session.reply:
            self.session.reply.cancel()
            await asyncio.gather(self.session.reply, return_exceptions=True)
        await self.session.cancel_draft()


def percentile(values, q):
    return round(float(np.percentile(values, q)), 3) if values else None


async def turn_taking(speech, clips) -> dict:
    """Delay after the real end of speech, and cutoffs inside a paused request."""
    out = {}
    for strategy in STRATEGIES:
        delays, cut, total, missed = [], 0, 0, 0
        for x in clips["complete"]:
            run = Run(speech, Scripted("Done."), strategy)
            await run.feed(np.concatenate([silence(0.3), x, silence(3.0)]))
            end = 0.3 + len(x) / SR
            found = run.first("endpoint")
            if not found:
                missed += 1
            elif found["audio_s"] < end:
                cut += 1
            else:
                delays.append(found["audio_s"] - end)
            total += 1
            await run.close()
        entry = {
            "complete_requests": total,
            "cut_before_end": cut,
            "never_ended": missed,
            "delay_p50_s": percentile(delays, 50),
            "delay_p95_s": percentile(delays, 95),
        }
        for pause in (0.4, 0.7, 1.0):
            premature = 0
            for head, tail in clips["paused"]:
                run = Run(speech, Scripted("Done."), strategy)
                await run.feed(
                    np.concatenate(
                        [silence(0.3), head, silence(pause), tail, silence(3.0)]
                    )
                )
                resume = 0.3 + len(head) / SR + pause
                found = run.first("endpoint")
                premature += bool(found and found["audio_s"] < resume)
                await run.close()
            entry[f"cutoffs_at_{int(pause * 1000)}ms_pause"] = (
                f"{premature}/{len(clips['paused'])}"
            )
        out[strategy] = entry
    return out


async def during_reply(speech, sound: np.ndarray) -> dict | None:
    """Start a long reply, then play ``sound`` into the microphone."""
    run = Run(speech, Scripted())
    await run.session.commit("tell me something")
    await run.session.reply
    onset = run.fed + 0.3
    await run.feed(np.concatenate([silence(0.3), sound, silence(0.8)]))
    hit = run.first("interrupt")
    await run.close()
    return {"after_s": hit["audio_s"] - onset} if hit else None


async def interruptions(speech, clips) -> dict:
    async def rate(sounds):
        hits = [await during_reply(speech, x) for x in sounds]
        return hits, f"{sum(h is not None for h in hits)}/{len(sounds)}"

    real, detected = await rate(clips["interrupts"])
    delays = [h["after_s"] for h in real if h]
    _, backchannel = await rate(clips["backchannels"])
    rng_noise = [
        scale_to_snr(clips["complete"][0], make_noise(kind, 2 * SR, seed), snr)
        for seed, (kind, snr) in enumerate(
            (k, s) for k in ("pink", "white", "hum") for s in (20, 10, 0)
        )
    ]
    _, noise = await rate(rng_noise)
    reply = render(speech, REPLY)[: 3 * SR]
    echo = {}
    for loss in (30, 20, 10):
        gain = 10 ** (-loss / 20)
        _, echo[f"{loss}dB_below_playback"] = await rate(
            [np.concatenate([silence(0.04), reply * gain])]
        )
    return {
        "genuine_interruptions_detected": detected,
        "onset_to_interrupt_p50_s": percentile(delays, 50),
        "onset_to_interrupt_p95_s": percentile(delays, 95),
        "false_interruptions_backchannel": backchannel,
        "false_interruptions_noise": noise,
        "false_interruptions_echo_without_browser_cancellation": echo,
    }


async def failures(speech) -> dict:
    out = {}
    for mode in ("error", "hang"):
        run = Run(speech, Scripted(fail=mode))
        start = time.monotonic()
        await run.session.commit("hello")
        if mode == "hang":
            await asyncio.sleep(0.2)
            await run.session.commit("are you there")
            recovered = any(e["type"] == "interrupt" for e in run.events)
        else:
            await run.session.reply
            run.session.brain = Scripted("Back again.")
            await run.session.commit("hello again")
            await run.session.reply
            recovered = run.first("complete") is not None
        out[mode] = {
            "session_stayed_usable": recovered,
            "seconds": round(time.monotonic() - start, 2),
        }
        await run.close()
    return out


async def live_turn(speech, brain, x, strategy, speculate) -> dict:
    run = Run(speech, brain, strategy, speculate)
    await run.feed(np.concatenate([silence(0.2), x]), realtime=True)
    spoken = time.monotonic()
    await run.feed(silence(3.0), realtime=True)
    if run.session.reply:
        await run.session.reply
    audio = run.first("audio")
    counts = {
        kind: sum(e["type"] == kind for e in run.events)
        for kind in ("speculating", "accepted", "discarded")
    }
    await run.close()
    return {"first_audio_s": audio["clock"] - spoken if audio else None, **counts}


async def response_latency(speech, brain, clips) -> dict:
    """Real-time pace, true end of speech to first synthesized audio."""
    out = {}
    for strategy, speculate in (
        ("fixed", False),
        ("adaptive", False),
        ("adaptive", True),
        ("learned", False),
        ("learned", True),
    ):
        rows = [
            await live_turn(speech, brain, x, strategy, speculate)
            for x in clips["complete"][:TURNS]
        ]
        values = [r["first_audio_s"] for r in rows if r["first_audio_s"] is not None]
        out[f"{strategy}{'+speculation' if speculate else ''}"] = {
            "turns": len(rows),
            "answered": len(values),
            "p50_s": percentile(values, 50),
            "p95_s": percentile(values, 95),
            **{
                key: sum(r[key] for r in rows)
                for key in ("speculating", "accepted", "discarded")
            },
        }
    return out


async def concurrency(speech, brain, clips) -> dict:
    out = {}
    for n in (1, 2, 4):
        cpu, wall = time.process_time(), time.monotonic()
        rows = await asyncio.gather(
            *(
                live_turn(speech, brain, clips["complete"][i], "adaptive", False)
                for i in range(n)
            )
        )
        values = [r["first_audio_s"] for r in rows if r["first_audio_s"] is not None]
        out[str(n)] = {
            "answered": f"{len(values)}/{n}",
            "p50_s": percentile(values, 50),
            "max_s": round(max(values), 3) if values else None,
            "cpu_seconds_per_wall_second": round(
                (time.process_time() - cpu) / (time.monotonic() - wall), 2
            ),
        }
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    out["peak_rss_mb"] = round(peak / 1e6)  # macOS reports bytes
    return out


def fixtures(speech) -> dict:
    complete = [
        render(speech, text, (i // 5) % 2)
        for i, _n, _city, _day, text in list(prompts())[:30]
    ]
    paused = [
        (render(speech, head), render(speech, tail))
        for head, tail in (
            ("I would like to book", "two seats to Delhi on Friday."),
            ("Can you book three seats to", "Mumbai on Monday."),
            ("I want to travel on Tuesday and", "I need five seats."),
            ("So the thing is,", "I need to change my booking."),
            ("Please book eight seats to Goa", "on Saturday morning."),
            ("My email address is", "linda at example dot com."),
            ("I was wondering if", "you could tell me the time."),
            ("Book fifteen seats to Chennai for", "next Wednesday please."),
        )
    ]
    interrupts = [
        render(speech, text, v)
        for v in (0, 1)
        for text in (
            "Stop, that is not what I asked.",
            "Wait, change it to Friday.",
            "Actually I want Mumbai.",
            "Hold on a second.",
            "No, cancel that.",
        )
    ]
    backchannels = [
        render(speech, text, v)
        for v in (0, 1)
        for text in ("Yeah.", "Okay.", "Mm hmm.", "Uh huh.", "Right.")
    ]
    return {
        "complete": complete,
        "paused": paused,
        "interrupts": interrupts,
        "backchannels": backchannels,
    }


async def main() -> None:
    speech = Speech()
    clips = fixtures(speech)
    result = {"turn_taking": await turn_taking(speech, clips)}
    print("turn taking done", flush=True)
    result["interruption"] = await interruptions(speech, clips)
    result["provider_failure"] = await failures(speech)
    print("interruptions done", flush=True)
    brain = Local()
    result["response_latency"] = await response_latency(speech, brain, clips)
    result["concurrency"] = await concurrency(speech, brain, clips)
    OUT.write_text(json.dumps(result, indent=2))  # noqa: ASYNC240 - run is over
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
