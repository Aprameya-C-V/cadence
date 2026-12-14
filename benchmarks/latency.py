"""Stage-wise latency for the local runtime and the streaming recogniser.

Text turns are driven through the public WebSocket SDK against a running local
server so each stage is measured from the client clock: connect, first agent
text, first synthesized audio, complete response and playback receipt. The
streaming recogniser is timed per corpus clip with its real-time factor.

Hosted latency, meaning Gemini Live or Whisper decoding times on the same
utterances, is not measured here because it needs hosted calls.

Start the server first, then:  uv run --no-sync python -m benchmarks.latency
Output: results/latency.json
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import numpy as np

from benchmarks.corpus import ROOT as CORPUS
from benchmarks.corpus import prompts
from cadence.sdk import session
from cadence.speech import Listener, Speech

URL = "ws://127.0.0.1:7860"
OUT = Path("results/latency.json")
STRATEGIES = ("fixed", "adaptive")
TURNS = 12


def percentiles(values: list[float], cuts=(50, 90, 95)) -> dict[str, float]:
    ordered = sorted(values)
    out = {}
    for cut in cuts:
        rank = max(0, min(len(ordered) - 1, round(cut / 100 * (len(ordered) - 1))))
        out[f"p{cut}"] = round(ordered[rank], 4)
    out["n"] = len(ordered)
    out["max"] = round(ordered[-1], 4)
    return out


async def turn(client, text: str, warmup: bool = False) -> dict[str, float | None]:
    sent = time.monotonic()
    await client.send("text", text=text)
    first_agent = first_audio = complete = None
    last = None
    agent_ms = audio_ms = 0.0
    async for event in client.events():
        now = time.monotonic() - sent
        kind = event["type"]
        if kind == "agent":
            first_agent = now
            agent_ms = float(event.get("ms", 0))
        elif kind == "audio":
            if first_audio is None:
                first_audio = now
            audio_ms += float(event.get("ms", 0))
            last = (event["turn"], event["seq"])
        elif kind == "complete":
            complete = now
            if last:
                await client.send("ack", turn=last[0], seq=last[1])
            break
        elif kind == "error":
            break
    if warmup:
        return {}
    return {
        "text_to_agent": first_agent,
        "text_to_first_audio": first_audio,
        "text_to_complete": complete,
        "agent_reported_ms": agent_ms / 1000,
        "audio_reported_ms": audio_ms / 1000,
        "overhead": (first_audio - (first_agent or 0) - audio_ms / 1000) if first_audio else None,
    }


async def runtime(strategy: str, texts: list[str]) -> dict:
    started = time.monotonic()
    async with session(URL, mode="local", strategy=strategy, speculate="false") as client:
        connect = time.monotonic() - started
        await turn(client, "Hello", warmup=True)
        rows = []
        for text in texts:
            rows.append(await turn(client, text))
    latencies = [row["text_to_complete"] for row in rows if row["text_to_complete"]]
    return {
        "connect_seconds": round(connect, 4),
        "turns": rows,
        "summary": {
            "text_to_agent": percentiles([r["text_to_agent"] for r in rows if r["text_to_agent"]]),
            "text_to_first_audio": percentiles(
                [r["text_to_first_audio"] for r in rows if r["text_to_first_audio"]]
            ),
            "text_to_complete": percentiles(latencies),
            "agent_reported": percentiles([r["agent_reported_ms"] for r in rows]),
            "audio_reported": percentiles([r["audio_reported_ms"] for r in rows]),
        },
    }


def asr() -> dict:
    speech = Speech()
    rows = []
    for i in range(50):
        x = np.load(CORPUS / f"{i}.npy").astype(np.float32)
        duration = len(x) / 16000
        listener = Listener(speech)
        pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
        started = time.monotonic()
        for start in range(0, len(pcm), 1024):
            frame = pcm[start : start + 1024]
            if len(frame) < 1024:
                frame = frame + b"\x00" * (1024 - len(frame))
            listener.feed(frame)
        listener.finish()
        elapsed = time.monotonic() - started
        rows.append({"i": i, "duration": round(duration, 3), "seconds": round(elapsed, 4), "rtf": round(elapsed / duration, 4)})
    return {
        "per_clip_seconds": percentiles([row["seconds"] for row in rows]),
        "real_time_factor": percentiles([row["rtf"] for row in rows]),
        "rows": rows,
    }


def main() -> None:
    texts = [text for _i, _n, _city, _day, text in prompts()][:TURNS]
    result = {"asr_zipformer_clean": asr(), "runtime": {}}
    for strategy in STRATEGIES:
        result["runtime"][strategy] = asyncio.run(runtime(strategy, texts))
    result["notes"] = (
        "Percentiles use nearest-rank on the small sample; p99 is not reported "
        "because n is 12 turns and 50 clips."
    )
    OUT.write_text(json.dumps(result, indent=2))
    print("asr per-clip", result["asr_zipformer_clean"]["per_clip_seconds"])
    print("asr rtf", result["asr_zipformer_clean"]["real_time_factor"])
    for strategy in STRATEGIES:
        print(strategy, "connect", result["runtime"][strategy]["connect_seconds"])
        for name, value in result["runtime"][strategy]["summary"].items():
            print(" ", name, value)


if __name__ == "__main__":
    main()
