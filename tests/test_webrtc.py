"""Tests for cadence.webrtc using two in-process aiortc peers.

No models are loaded: the session factory is a fake that speaks the same
`run(ws)` contract as `cadence.runtime.Session`.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from fractions import Fraction

import numpy as np
import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

aiortc = pytest.importorskip("aiortc")
av = pytest.importorskip("av")
webrtc = pytest.importorskip("cadence.webrtc")

RTCPeerConnection = aiortc.RTCPeerConnection
RTCSessionDescription = aiortc.RTCSessionDescription
AudioStreamTrack = aiortc.mediastreams.AudioStreamTrack
MediaStreamError = aiortc.mediastreams.MediaStreamError


def _tone(rate: int, seconds: float, amplitude: int = 4000) -> bytes:
    samples = int(rate * seconds)
    t = np.arange(samples) / rate
    return (np.sin(2 * np.pi * 440 * t) * amplitude).astype("<i2").tobytes()


class ToneSpeech:
    def __init__(self, rate: int = 24000):
        self.rate = rate
        self.pcm = _tone(rate, 0.3)

    def synth(self, text: str, voice: int = 0) -> tuple[bytes, int]:
        return self.pcm, self.rate


class FakeSession:
    """Same construction and run(ws) contract as runtime.Session."""

    def __init__(self, speech=None, brain=None, emit=None, strategy=None):
        self.speech = speech
        self.brain = brain
        self.emit = emit
        self.strategy = strategy
        self.frames: list[int] = []
        self.messages: list[dict] = []

    async def run(self, ws):
        pcm, rate = self.speech.synth("Hello.", 0)
        await self.emit("ready", context="phrase")
        await self.emit("agent", text="Hello there.", turn=1)
        await self.emit(
            "audio",
            turn=1,
            seq=0,
            rate=rate,
            ms=1,
            data=base64.b64encode(pcm).decode(),
        )
        await self.emit("complete", turn=1)
        while True:
            event = await ws.receive()
            if event["type"] == "websocket.disconnect":
                return
            if data := event.get("bytes"):
                self.frames.append(len(data))
            elif raw := event.get("text"):
                message = json.loads(raw)
                self.messages.append(message)
                if message.get("type") == "text" and message.get("text") == "stop":
                    return


class ClientTone(AudioStreamTrack):
    kind = "audio"

    def __init__(self, rate: int = 48000, frames: int = 250):
        super().__init__()
        self.rate = rate
        self.left = frames
        self.pts = 0
        self.next: float | None = None
        samples = rate // 50
        self.mono = np.frombuffer(_tone(rate, samples / rate), dtype="<i2")

    async def recv(self):
        if self.left <= 0 or self.readyState != "live":
            raise MediaStreamError
        self.left -= 1
        now = time.monotonic()
        if self.next is None:
            self.next = now
        self.next += 0.02
        delay = self.next - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        frame = av.AudioFrame(
            format="s16", layout="stereo", samples=len(self.mono)
        )
        frame.planes[0].update(np.repeat(self.mono, 2).tobytes())
        frame.sample_rate = self.rate
        frame.pts = self.pts
        frame.time_base = Fraction(1, self.rate)
        self.pts += len(self.mono)
        return frame


async def _until(predicate, seconds: float = 8.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.05)
    return False


def _app(session_factory, *, slots=None):
    app = FastAPI()
    app.include_router(
        webrtc.router(
            slots or asyncio.Semaphore(1),
            ToneSpeech(),
            {"local": object()},
            session_factory=session_factory,
        )
    )
    return app


@pytest.mark.asyncio
async def test_agent_track_acks_phrase_and_flushes():
    acked: list[tuple[int, int]] = []
    track = webrtc.AgentTrack(lambda turn, seq: acked.append((turn, seq)))
    track.push(_tone(24000, 0.1), 24000, 3, 7)
    first = await track.recv()
    assert first.sample_rate == 48000
    while track.pending:
        await track.recv()
    assert acked == [(3, 7)]

    track.push(_tone(24000, 0.2), 24000, 4, 0)
    assert track.pending > 0
    track.flush()
    assert track.pending == 0


@pytest.mark.asyncio
async def test_ingest_resamples_to_512_samples():
    inbox: asyncio.Queue = asyncio.Queue(maxsize=16)
    ingest = webrtc._Ingest(inbox)
    rate = 48000
    samples = rate // 10
    frame = av.AudioFrame(format="s16", layout="stereo", samples=samples)
    mono = np.frombuffer(_tone(rate, 0.1), dtype="<i2")
    frame.planes[0].update(np.repeat(mono, 2).tobytes())
    frame.sample_rate = rate
    frame.pts = 0
    frame.time_base = Fraction(1, rate)
    ingest.push(frame)
    chunks = []
    while not inbox.empty():
        chunks.append(inbox.get_nowait())
    assert len(chunks) == 3
    assert all(len(item["bytes"]) == 1024 for item in chunks)
    ingest.close()
    tail = inbox.get_nowait()
    assert len(tail["bytes"]) == 1024


@pytest.mark.asyncio
async def test_offer_streams_audio_events_and_messages():
    fake = FakeSession()

    def factory(speech, brain, emit, strategy):
        fake.speech, fake.brain, fake.emit, fake.strategy = speech, brain, emit, strategy
        return fake

    app = _app(factory)
    pc = RTCPeerConnection()
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            source = ClientTone()
            pc.addTrack(source)
            channel = pc.createDataChannel("events")
            events: list[dict] = []
            rms: list[int] = []

            @channel.on("message")
            def on_message(raw):
                events.append(json.loads(raw))

            @pc.on("track")
            def on_track(track):
                async def collect():
                    while True:
                        try:
                            frame = await track.recv()
                        except MediaStreamError:
                            return
                        rms.append(int(np.abs(frame.to_ndarray()).max()))

                asyncio.create_task(collect())

            offer = await pc.createOffer()
            await pc.setLocalDescription(offer)
            response = await client.post(
                "/webrtc/offer",
                json={
                    "sdp": pc.localDescription.sdp,
                    "type": "offer",
                    "strategy": "adaptive",
                },
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["type"] == "answer"
            assert "m=audio" in body["sdp"]
            assert body["strategy"] == "adaptive"
            await pc.setRemoteDescription(
                RTCSessionDescription(sdp=body["sdp"], type=body["type"])
            )

            assert await _until(lambda: pc.connectionState == "connected")
            assert await _until(lambda: channel.readyState == "open")
            assert await _until(lambda: len(fake.frames) >= 5)
            assert set(fake.frames) == {1024}
            assert await _until(lambda: len(rms) > 5)
            assert max(rms) > 100
            assert await _until(
                lambda: any(
                    event.get("type") == "ack" and event.get("source") == "track"
                    for event in events
                )
            ), events
            kinds = {event["type"] for event in events}
            assert {"ready", "agent", "audio", "complete"} <= kinds
            audio = next(event for event in events if event["type"] == "audio")
            assert audio["track"] is True
            assert "data" not in audio

            channel.send(json.dumps({"type": "text", "text": "hello webrtc"}))
            channel.send(json.dumps({"type": "interrupt"}))
            assert await _until(
                lambda: any(msg["type"] == "text" for msg in fake.messages)
            )
            assert await _until(
                lambda: any(msg["type"] == "interrupt" for msg in fake.messages)
            )
            channel.send(json.dumps({"type": "text", "text": "stop"}))
            assert await _until(
                lambda: any(msg.get("text") == "stop" for msg in fake.messages)
            )
            await asyncio.sleep(0.1)
    finally:
        await pc.close()


@pytest.mark.asyncio
async def test_session_limit_and_strategy():
    slots = asyncio.Semaphore(1)
    await slots.acquire()
    app = _app(lambda *args: FakeSession(), slots=slots)
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/webrtc/offer", json={"sdp": "v=0", "type": "offer"}
        )
        assert response.status_code == 503
        response = await client.post(
            "/webrtc/offer",
            json={"sdp": "v=0", "type": "offer", "strategy": "unknown"},
        )
        assert response.status_code == 422


@pytest.mark.asyncio
async def test_peer_that_never_connects_frees_its_slot(monkeypatch):
    from aiortc import RTCPeerConnection

    import cadence.webrtc as webrtc

    monkeypatch.setattr(webrtc, "CONNECT_SECONDS", 0.05)
    slots = asyncio.Semaphore(1)
    client = RTCPeerConnection()
    client.addTransceiver("audio")
    await client.setLocalDescription(await client.createOffer())
    await slots.acquire()
    peer = webrtc.Peer(None, None, "adaptive", slots.release)
    await peer.answer(client.localDescription.sdp, "offer")
    await asyncio.sleep(0.5)
    assert peer.closed and not slots.locked()
    await client.close()
