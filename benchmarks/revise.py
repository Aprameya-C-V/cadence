"""Exercise revision, interruption and stale confirmation rejection in one session."""

import asyncio
import json

from cadence.sdk import session


async def main():
    async with session(strategy="fixed", tune=True) as client:

        async def turn(text, cut=False):
            await client.send("text", text=text)
            status = None
            async with asyncio.timeout(45):
                async for e in client.events():
                    e.pop("data", None)
                    print(json.dumps(e), flush=True)
                    if e["type"] == "tool":
                        status = e["state"]
                    if e["type"] == "audio":
                        if cut:
                            await client.send("interrupt")
                            cut = False
                    if status is not None and e["type"] in ("interrupt", "complete"):
                        if (
                            e["type"] == "complete"
                            and text == "budget 1100 milliseconds"
                        ):
                            continue
                        return status
                    if e["type"] == "error":
                        raise RuntimeError(e)

        await turn("budget 1100 milliseconds", True)
        assert (await turn("confirm"))["revision"] == 0
        assert (await turn("compare both runs"))[
            "proposal"
        ] == "adaptive with speculation off"
        # A separate browser test verifies playback. This SDK probe intentionally
        # leaves audio unacknowledged to check stale confirmation rejection.
        assert (await turn("confirm"))["revision"] == 0


if __name__ == "__main__":
    asyncio.run(main())
