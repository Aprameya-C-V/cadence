"""WebRTC transport for Cadence (CD-01, CD-02).

```text
POST /webrtc/offer {"sdp": ..., "type": "offer", "strategy": "adaptive"}
  -> {"sdp": ..., "type": "answer", "strategy": ...}
```

Incoming Opus is decoded by aiortc and resampled by PyAV to 16 kHz mono s16.
The PCM is cut into 512-sample (1024-byte) frames and delivered through
:class:`AudioSocket`, which implements exactly what `Session.run(ws)` uses:
`receive()` returning `{"type": ..., "bytes"|"text": ...}`.  Session events
travel as JSON on the client's data channel; client `ack`, `interrupt` and
`text` messages arrive on the same channel.  Agent PCM is resampled to 48 kHz
and sent on an outgoing audio track, not inside the JSON events.

Acknowledgement semantics: when the last frame of a phrase (one `audio`
event, turn + seq) has been pulled from the outgoing track, this module sends
`{"type": "ack", "turn": ..., "seq": ..., "source": "track"}`.  That only
proves the local track was drained: aiortc has handed the frame to the sender,
not that the browser decoded or played it.  It is therefore weaker than a
client receipt, and it is not fed back into the session's playback history.
Session history still advances only on client acks, so a client that never
acks keeps `heard` empty, the conservative choice.

Every queue is bounded: inbound audio keeps the newest frames, agent audio
drops the oldest frames when the peer is not consuming, and unsent data-channel
messages drop the oldest.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from collections import deque
from collections.abc import Callable, Mapping
from fractions import Fraction
from typing import Any

import av
from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import AudioStreamTrack, MediaStreamError
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .runtime import Session

__all__ = ["AudioSocket", "AgentTrack", "Peer", "router"]

IN_RATE = 16000
OUT_RATE = 48000
FRAME_BYTES = 1024  # 512 samples of s16
PTIME = 0.020
OUT_SAMPLES = int(OUT_RATE * PTIME)
INBOX = 64
AUDIO_QUEUE = 250  # five seconds of 20 ms frames
EVENT_QUEUE = 256
MAX_SDP = 200_000
# A peer that has not sent audio by then is dropped and its slot freed.
CONNECT_SECONDS = 30.0
STRATEGIES = ("adaptive", "fixed", "vad", "prosody", "learned", "fused")


class Offer(BaseModel):
    sdp: str = Field(min_length=1, max_length=MAX_SDP)
    type: str = "offer"
    strategy: str = "adaptive"
    mode: str | None = Field(default=None, max_length=32)


def _put(queue: asyncio.Queue, item: Any) -> None:
    """Put without blocking; a full queue loses its oldest item."""
    if queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:  # pragma: no cover - full means non-empty
            pass
    queue.put_nowait(item)


class AudioSocket:
    """The two-method websocket stand-in that `Session.run` needs."""

    def __init__(self, inbox: asyncio.Queue, emit: Callable[..., Any]):
        self.inbox = inbox
        self._emit = emit

    async def receive(self) -> dict[str, Any]:
        return await self.inbox.get()

    async def send_json(self, payload: dict[str, Any]) -> None:
        body = dict(payload)
        await self._emit(body.pop("type", "event"), **body)


class AgentTrack(AudioStreamTrack):
    """Outgoing 48 kHz mono track fed by session audio events."""

    def __init__(self, on_ack: Callable[[int, int], None] | None = None):
        super().__init__()
        self._queue: asyncio.Queue[tuple[av.AudioFrame, int, int, bool]] = (
            asyncio.Queue(maxsize=AUDIO_QUEUE)
        )
        self._on_ack = on_ack
        self._next: float | None = None
        self._pts = 0

    @property
    def pending(self) -> int:
        return self._queue.qsize()

    def push(self, pcm: bytes, rate: int, turn: int, seq: int) -> None:
        """Queue one phrase, marking its last frame as the acknowledgement point."""
        chunks = _resample(pcm, rate)
        for index, chunk in enumerate(chunks):
            samples = len(chunk) // 2
            frame = av.AudioFrame(format="s16", layout="mono", samples=samples)
            frame.planes[0].update(chunk)
            frame.sample_rate = OUT_RATE
            frame.pts = self._pts
            frame.time_base = Fraction(1, OUT_RATE)
            self._pts += samples
            _put(self._queue, (frame, turn, seq, index == len(chunks) - 1))

    def flush(self) -> None:
        """Drop queued agent audio (interrupt)."""
        while True:
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                return

    def _silence(self) -> av.AudioFrame:
        frame = av.AudioFrame(format="s16", layout="mono", samples=OUT_SAMPLES)
        frame.planes[0].update(bytes(OUT_SAMPLES * 2))
        frame.sample_rate = OUT_RATE
        frame.pts = self._pts
        frame.time_base = Fraction(1, OUT_RATE)
        self._pts += OUT_SAMPLES
        return frame

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise MediaStreamError
        now = time.monotonic()
        if self._next is None:
            self._next = now
        wait = self._next - now
        if wait > 0:
            await asyncio.sleep(wait)
        self._next = max(self._next + PTIME, time.monotonic())
        try:
            frame, turn, seq, last = self._queue.get_nowait()
        except asyncio.QueueEmpty:
            return self._silence()
        if last and self._on_ack is not None:
            self._on_ack(turn, seq)
        return frame


def _resample(pcm: bytes, rate: int) -> list[bytes]:
    """Resample s16 mono PCM to 48 kHz, padded to whole 20 ms frames."""
    if not isinstance(pcm, bytes) or not pcm:
        return []
    if rate not in (8000, 12000, 16000, 24000, 32000, 44100, 48000):
        raise ValueError(f"unsupported sample rate {rate}")
    pcm = pcm[: len(pcm) // 2 * 2]
    if not pcm:
        return []
    frame = av.AudioFrame(format="s16", layout="mono", samples=len(pcm) // 2)
    frame.planes[0].update(pcm)
    frame.sample_rate = rate
    frame.pts = 0
    frame.time_base = Fraction(1, rate)
    resampler = av.AudioResampler(format="s16", layout="mono", rate=OUT_RATE)
    data = bytearray()
    for out in resampler.resample(frame):
        data.extend(out.to_ndarray().tobytes())
    step = OUT_SAMPLES * 2
    chunks = [bytes(data[offset : offset + step]) for offset in range(0, len(data), step)]
    if chunks and len(chunks[-1]) < step:
        chunks[-1] += bytes(step - len(chunks[-1]))
    return chunks


class _Ingest:
    """Decode-side resampler: any audio frame -> 512-sample 16 kHz mono frames."""

    def __init__(self, inbox: asyncio.Queue):
        self.inbox = inbox
        self.resampler = av.AudioResampler(
            format="s16", layout="mono", rate=IN_RATE
        )
        self.buffer = bytearray()

    def push(self, frame: av.AudioFrame) -> None:
        for out in self.resampler.resample(frame):
            self.buffer.extend(out.to_ndarray().tobytes())
        while len(self.buffer) >= FRAME_BYTES:
            chunk = bytes(self.buffer[:FRAME_BYTES])
            del self.buffer[:FRAME_BYTES]
            _put(self.inbox, {"type": "websocket.receive", "bytes": chunk})

    def close(self) -> None:
        for out in self.resampler.resample(None):
            self.buffer.extend(out.to_ndarray().tobytes())
        if not self.buffer:
            return
        chunk = bytes(self.buffer[:FRAME_BYTES])
        self.buffer.clear()
        _put(self.inbox, {"type": "websocket.receive", "bytes": chunk.ljust(FRAME_BYTES, b"\0")})


class Peer:
    """One transport connection: peer connection, session task and queues."""

    def __init__(
        self,
        speech: Any,
        brain: Any,
        strategy: str,
        release: Callable[[], None],
        *,
        session_factory: Callable[..., Any] = Session,
        max_seconds: float = 300.0,
    ):
        self.speech = speech
        self.brain = brain
        self.strategy = strategy
        self.release = release
        self.session_factory = session_factory
        self.max_seconds = max_seconds
        self.inbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=INBOX)
        self.events: deque[str] = deque(maxlen=EVENT_QUEUE)
        self.track = AgentTrack(self._acked)
        self.pc = RTCPeerConnection()
        self.pc.addTrack(self.track)
        self.channel: Any = None
        self.tasks: set[asyncio.Task[Any]] = set()
        self.session: asyncio.Task[Any] | None = None
        self.closed = False
        self._released = False
        self.pc.on("datachannel")(self._on_channel)
        self.pc.on("track")(self._on_track)
        self.pc.on("connectionstatechange")(self._on_state)

    async def answer(self, sdp: str, kind: str) -> RTCSessionDescription:
        await self.pc.setRemoteDescription(RTCSessionDescription(sdp=sdp, type=kind))
        await self.pc.setLocalDescription(await self.pc.createAnswer())
        local = self.pc.localDescription
        if local is None:  # pragma: no cover - aiortc always produces one
            raise RuntimeError("peer connection produced no local description")
        self._spawn(self._expire())
        return local

    async def _expire(self) -> None:
        await asyncio.sleep(CONNECT_SECONDS)
        if self.session is None:
            await self.close()

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def _send(self, payload: dict[str, Any]) -> None:
        text = json.dumps(payload, separators=(",", ":"))
        channel = self.channel
        if channel is not None and channel.readyState == "open":
            try:
                channel.send(text)
                return
            except Exception:  # noqa: BLE001 - channel can close between checks
                pass
        self.events.append(text)

    def _flush(self) -> None:
        channel = self.channel
        if channel is None or channel.readyState != "open":
            return
        while self.events:
            try:
                channel.send(self.events[0])
            except Exception:  # noqa: BLE001 - keep the rest for a later open
                return
            self.events.popleft()

    def _acked(self, turn: int, seq: int) -> None:
        self._send({"type": "ack", "turn": turn, "seq": seq, "source": "track"})

    def _on_channel(self, channel: Any) -> None:
        self.channel = channel
        channel.on("open")(self._flush)
        channel.on("close")(self._on_channel_close)
        channel.on("message")(self._on_message)
        # aiortc can deliver an already-open channel; flush without waiting.
        self._flush()

    def _on_channel_close(self) -> None:
        if not self.closed:
            self._spawn(self.close())

    def _on_message(self, raw: Any) -> None:
        if not isinstance(raw, str) or len(raw) > 4096:
            return
        try:
            msg = json.loads(raw)
        except ValueError:
            return
        if not isinstance(msg, dict) or msg.get("type") not in (
            "ack",
            "interrupt",
            "text",
        ):
            return
        if msg["type"] == "interrupt":
            self.track.flush()
        _put(self.inbox, {"type": "websocket.receive", "text": raw})

    def _on_track(self, track: MediaStreamTrack) -> None:
        if track.kind != "audio" or self.session is not None:
            return
        ingest = _Ingest(self.inbox)
        self._spawn(self._consume(track, ingest))
        self.session = self._spawn(self._run())

    def _on_state(self) -> None:
        if self.pc.connectionState in ("failed", "closed"):
            self._spawn(self.close())

    async def _consume(self, track: MediaStreamTrack, ingest: _Ingest) -> None:
        try:
            while not self.closed:
                try:
                    frame = await track.recv()
                except MediaStreamError:
                    return
                ingest.push(frame)
        finally:
            ingest.close()

    async def emit(self, kind: str, **args: Any) -> None:
        if kind == "audio":
            data = args.pop("data", "")
            turn, seq = args.get("turn"), args.get("seq")
            if isinstance(data, str) and isinstance(turn, int) and isinstance(seq, int):
                try:
                    pcm = base64.b64decode(data, validate=True)
                    self.track.push(pcm, int(args.get("rate", OUT_RATE)), turn, seq)
                except (ValueError, TypeError):
                    pass
            args["track"] = True
        elif kind == "interrupt":
            self.track.flush()
        self._send({"type": kind, **args})

    async def _run(self) -> None:
        socket = AudioSocket(self.inbox, self.emit)
        try:
            async with asyncio.timeout(self.max_seconds):
                await self.session_factory(
                    self.speech, self.brain, self.emit, self.strategy
                ).run(socket)
        except TimeoutError:
            self._send({"type": "error", "text": "Five minute session limit"})
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate one connection
            self._send({"type": "error", "text": type(exc).__name__})
        finally:
            await self.close()

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        current = asyncio.current_task()
        pending = [task for task in self.tasks if task is not current]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        self.track.stop()
        try:
            await self.pc.close()
        except Exception:  # noqa: BLE001 - shutting down is best effort
            pass
        if not self._released:
            self._released = True
            self.release()


def _resolve(value: Any) -> Any:
    """Accept an object or a zero-argument provider (lambda/bound function)."""
    if callable(value) and not isinstance(value, Mapping):
        return value()
    return value


def router(
    slots: asyncio.Semaphore,
    speech: Any,
    brains: Any,
    *,
    session_factory: Callable[..., Any] = Session,
    max_seconds: float = 300.0,
    mode: str = "local",
) -> APIRouter:
    """Build the /webrtc router around the app's semaphore and models.

    `speech` and `brains` may be objects or zero-argument providers, so the
    caller can bind `app.state` lazily without this module importing the app.
    `brains` may be a mapping of mode name to brain (the api.py layout).
    """
    if not isinstance(slots, asyncio.Semaphore):
        raise TypeError("slots must be an asyncio.Semaphore")
    api = APIRouter()

    @api.post("/webrtc/offer")
    async def offer(body: Offer) -> dict[str, Any]:
        if body.type != "offer":
            raise HTTPException(status_code=400, detail="expected an SDP offer")
        if body.strategy not in STRATEGIES:
            raise HTTPException(status_code=422, detail="unknown strategy")
        speech_obj = _resolve(speech)
        brain_obj = _resolve(brains)
        if isinstance(brain_obj, Mapping):
            name = body.mode or mode
            if name not in brain_obj:
                raise HTTPException(status_code=422, detail="unknown mode")
            brain_obj = _resolve(brain_obj[name])
        if speech_obj is None or brain_obj is None:
            raise HTTPException(status_code=503, detail="Session is not ready")
        if slots.locked():
            raise HTTPException(status_code=503, detail="Session limit reached")
        await slots.acquire()
        peer = Peer(
            speech_obj,
            brain_obj,
            body.strategy,
            slots.release,
            session_factory=session_factory,
            max_seconds=max_seconds,
        )
        try:
            answer = await peer.answer(body.sdp, body.type)
        except Exception:
            await peer.close()
            raise
        return {
            "sdp": answer.sdp,
            "type": answer.type,
            "strategy": body.strategy,
            "mode": body.mode or mode,
        }

    return api
