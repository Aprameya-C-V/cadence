"""Replay generated microphone input through actual local WebSocket capture."""

import asyncio
import json
from pathlib import Path

from benchmarks.fixtures import load
from cadence.sdk import session


async def run():
    rows = []
    async with session(mode="booking", strategy="prosody", fault=True) as client:
        for i in (0, 1, 2):
            samples = (load(i) * 32767).astype("<i2").tobytes()

            async def send(data):
                for k in range(0, len(data), 1024):
                    await client.audio(data[k : k + 1024].ljust(1024, b"\0"))
                    await asyncio.sleep(0.032)

            task = asyncio.create_task(send(samples))
            try:
                async with asyncio.timeout(25):
                    async for e in client.events():
                        if e["type"] == "signal":
                            continue
                        e.pop("data", None)
                        rows.append(e)
                        print(e, flush=True)
                        if e["type"] == "audio":
                            if i == 0:
                                await client.send("interrupt")
                            else:
                                # Protocol receipt, independent of the browser playback test.
                                await client.send("ack", turn=e["turn"], seq=e["seq"])
                        if e["type"] in ("receipt", "interrupt", "error", "ignored"):
                            break
            finally:
                await task
                await asyncio.to_thread(
                    Path("results/voice.json").write_text, json.dumps(rows, indent=2)
                )


if __name__ == "__main__":
    asyncio.run(run())
