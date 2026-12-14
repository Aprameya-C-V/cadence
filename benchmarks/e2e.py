"""End of user speech to first agent audio, at real-time pace, local models.

Run:  uv run --no-sync python -m benchmarks.e2e
"""

from __future__ import annotations

import asyncio
import json
import platform
from pathlib import Path

from benchmarks.runtime_bench import fixtures, live_turn, np
from cadence.providers import Local
from cadence.speech import THREADS, Speech

TURNS = 20


async def main() -> None:
    speech, brain = Speech(), Local()
    clips = fixtures(speech)["complete"]
    result = {
        "hardware": f"Apple M4, 16 GB, CPU only ({platform.machine()})",
        "models": "Silero VAD, streaming Zipformer, Qwen2.5-0.5B Q4, Kokoro",
        "threads": THREADS,
        "note": "server-side first audio; client playback latency not included",
    }
    for strategy in ("learned", "fused"):
        values = []
        for i in range(TURNS):
            row = await live_turn(speech, brain, clips[i % len(clips)], strategy, False)
            if row["first_audio_s"] is not None:
                values.append(row["first_audio_s"])
        result[strategy] = {
            "turns": TURNS,
            "answered": len(values),
            **{f"p{q}_s": round(float(np.percentile(values, q)), 3) for q in (50, 95, 99)},
        }
        print(strategy, result[strategy], flush=True)
    Path("results/e2e.json").write_text(json.dumps(result, indent=2))  # noqa: ASYNC240


if __name__ == "__main__":
    asyncio.run(main())
