"""Repeatable local audio replay. Never substitute this for acoustic latency."""

import asyncio
import json
import subprocess
import time
from pathlib import Path

from cadence.sdk import session


async def replay(strategy, speculate, pcm):
    async with session(strategy=strategy, speculate=speculate) as client:
        start = time.monotonic()

        async def feed():
            for offset in range(0, len(pcm), 1024):
                await asyncio.sleep(max(0, start + offset / 32000 - time.monotonic()))
                await client.audio(pcm[offset : offset + 1024].ljust(1024, b"\0"))

        task = asyncio.create_task(feed())
        try:
            events = []
            async with asyncio.timeout(25):
                async for event in client.events():
                    event.pop("data", None)
                    events.append(event)
                    if event["type"] in ("error", "audio"):
                        return {
                            "strategy": strategy,
                            "speculate": speculate,
                            "events": events,
                        }
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def main():
    fixture = Path("evidence/input.wav")
    pcm = await asyncio.to_thread(
        subprocess.check_output,
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            str(fixture),
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-",
        ],
    )
    for strategy in ["fixed", "vad", "adaptive"]:
        for spec in [False, True]:
            print(json.dumps(await replay(strategy, spec, pcm)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
