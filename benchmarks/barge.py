"""Inject the same recorded speech while a longer clock answer is in flight."""

import asyncio
import json
import subprocess

from cadence.sdk import session


async def main(pcm):
    async with session() as client:
        await client.send("text", text="what time is it")
        async with asyncio.timeout(25):
            async for event in client.events():
                if event["type"] == "audio":
                    break

            async def inject():
                for k in range(0, len(pcm), 1024):
                    await client.audio(pcm[k : k + 1024].ljust(1024, b"\0"))
                    await asyncio.sleep(0.032)

            feed = asyncio.create_task(inject())
            interrupted = False
            try:
                async for event in client.events():
                    event.pop("data", None)
                    print(json.dumps(event), flush=True)
                    if event["type"] == "interrupt":
                        assert event["text"] == ""
                        interrupted = True
                    if event["type"] == "audio":
                        assert interrupted and event["turn"] == 2
                        return
                raise RuntimeError("Socket closed early")
            finally:
                feed.cancel()
                await asyncio.gather(feed, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(
        main(
            subprocess.check_output(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-i",
                    "evidence/input.wav",
                    "-ar",
                    "16000",
                    "-f",
                    "s16le",
                    "-",
                ]
            )
        )
    )
