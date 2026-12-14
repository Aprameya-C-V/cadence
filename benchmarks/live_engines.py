"""Live API arm of the engine comparison.

The Live models accept audio in and return a provider transcript plus a spoken
reply. This harness streams each clip into a live session, records the input
transcription, and merges the rows into results/engines.json. Time is wall time
from socket open to the end of the model turn, so it includes the reply the
model decides to speak, which a transcription-only engine does not pay.

The Live endpoint needs api_version v1alpha on this key. v1beta answers 404.

Run:  uv run --no-sync python -m benchmarks.live_engines
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np

from benchmarks.corpus import prompts
from benchmarks.engines import CONDITIONS, OUT, audio, score, summarize

MODELS = ("gemini-4-live", "gemini-3.8-live")
CHUNK = 3200
CONCURRENCY = int(os.getenv("LIVE_CONCURRENCY", "4"))


def api_key() -> str:
    return os.getenv("GEMINI_API_KEY") or (
        Path.home().joinpath(".config/gemini-api-key").read_text().strip()
    )


async def transcribe(model: str, x: np.ndarray) -> tuple[str, float, float]:
    from google import genai
    from google.genai import types

    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"], input_audio_transcription={}
    )
    started = time.monotonic()
    client = genai.Client(
        api_key=api_key(),
        http_options=types.HttpOptions(api_version="v1alpha"),
    )
    async with client.aio as api:
        async with api.live.connect(model=model, config=config) as live:
            opened = time.monotonic()
            for start in range(0, len(pcm), CHUNK):
                await live.send_realtime_input(
                    audio=types.Blob(
                        data=pcm[start : start + CHUNK],
                        mime_type="audio/pcm;rate=16000",
                    )
                )
            await asyncio.sleep(0.2)
            await live.send_realtime_input(audio_stream_end=True)
            text = ""
            completed = False
            try:
                async with asyncio.timeout(30):
                    async for message in live.receive():
                        content = message.server_content
                        if not content:
                            continue
                        if (
                            content.input_transcription
                            and content.input_transcription.text
                        ):
                            text += content.input_transcription.text
                        if content.turn_complete:
                            completed = True
                            break
            except TimeoutError:
                pass
            finished = time.monotonic()
    if not completed:
        raise TimeoutError("live turn did not complete")
    return text, opened - started, finished - opened


async def run_clip(sem: asyncio.Semaphore, model: str, i: int, label: str, snr):
    _i, n, city, day, _text = list(prompts())[i]
    x = audio(i, snr)
    async with sem:
        failure = None
        heard = ""
        setup = turn = 0.0
        attempts = 0
        for attempt in range(4):
            attempts = attempt + 1
            try:
                heard, setup, turn = await transcribe(model, x)
                failure = None
                break
            except Exception as exc:  # noqa: BLE001 - record provider failures
                failure = f"{type(exc).__name__}: {exc}"[:200]
                await asyncio.sleep(2**attempt + 2)
        row = {
            "engine": model,
            "i": i,
            "noise": label,
            "seconds": round(setup + turn, 3),
            "setup_seconds": round(setup, 3),
            "turn_seconds": round(turn, 3),
            "failure": failure,
            "attempts": attempts,
            "note": failure,
            **score(heard, n, city, day),
            "expected": {"n": n, "city": city, "day": day},
        }
        print(
            model, label, i, attempts, round(setup + turn, 1), heard, flush=True
        )
        return row


async def main() -> None:
    sem = asyncio.Semaphore(CONCURRENCY)
    jobs = [
        run_clip(sem, model, i, label, snr)
        for model in MODELS
        for i in range(len(list(prompts())))
        for label, snr in CONDITIONS
    ]
    rows = await asyncio.gather(*jobs)
    kept = []
    if OUT.exists():
        kept = [row for row in json.loads(OUT.read_text())["rows"] if row["engine"] not in MODELS]
    merged = kept + list(rows)
    summary = summarize(merged)
    OUT.write_text(json.dumps({"summary": summary, "rows": merged}, indent=2))
    for key in sorted(summary):
        if any(model in key for model in MODELS):
            print(key, summary[key])


if __name__ == "__main__":
    asyncio.run(main())
