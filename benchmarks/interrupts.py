"""Interruption handling on a larger set of generated clips, in audio time.

``pause`` is when Cadence tells the client to pause playback, ``stop`` when it
commits to dropping the reply. Client audio output latency is not included, and
nothing here is measured at a loudspeaker.

Run:  uv run --no-sync python -m benchmarks.interrupts
"""

from __future__ import annotations

import asyncio
import functools
import json
from pathlib import Path

from benchmarks.runtime_bench import (
    REPLY,
    SR,
    Run,
    Scripted,
    make_noise,
    np,
    render,
    scale_to_snr,
    silence,
)
from cadence.speech import Speech

VOICES = range(8)
INTERRUPTS = (
    "Stop.", "Wait, change it to Friday.", "Actually I want Mumbai.",
    "Hold on a second.", "No, cancel that.", "That is not what I asked.",
    "Can you tell me the time instead?", "I need three seats, not two.",
    "Let me change the destination.", "Sorry, I meant Saturday.",
)  # fmt: skip
ACKS = ("Yeah.", "Okay.", "Mm hmm.", "Uh huh.", "Right.")


async def one(speech, sound) -> dict:
    run = Run(speech, Scripted())
    await run.session.commit("tell me something")
    await run.session.reply
    onset = run.fed + 0.3
    await run.feed(np.concatenate([silence(0.3), sound, silence(0.8)]))
    pause, stop = run.first("hold"), run.first("interrupt")
    resumed = run.first("resume")
    await run.close()
    return {
        "pause_s": pause["audio_s"] - onset if pause else None,
        "stop_s": stop["audio_s"] - onset if stop else None,
        "resumed": bool(resumed),
    }


def summary(rows) -> dict:
    out = {
        "clips": len(rows),
        "paused": sum(r["pause_s"] is not None for r in rows),
        "stopped": sum(r["stop_s"] is not None for r in rows),
        "paused_then_resumed": sum(r["resumed"] for r in rows),
    }
    for key in ("pause_s", "stop_s"):
        values = [r[key] for r in rows if r[key] is not None]
        if values:
            out[key] = {
                f"p{q}": round(float(np.percentile(values, q)), 3) for q in (50, 95)
            }
    return out


async def main() -> None:
    speech = Speech()
    speech.synth = functools.cache(speech.synth)
    clips = {
        "interruptions": [render(speech, t, v) for v in VOICES for t in INTERRUPTS],
        "acknowledgements": [render(speech, t, v) for v in VOICES for t in ACKS],
    }
    base = render(speech, "Book two seats to Delhi on Friday.")
    clips["noise"] = [
        scale_to_snr(base, make_noise(kind, 2 * SR, 10 * i + j), snr)
        for i, kind in enumerate(("pink", "white", "hum"))
        for j, snr in enumerate((20, 15, 10, 5, 0, -5))
    ]
    reply = render(speech, REPLY)
    clips["echo"] = [
        reply[start * SR : (start + 3) * SR] * 10 ** (-loss / 20)
        for start in (0, 2, 4)
        for loss in (30, 20, 15, 10)
    ]
    result = {
        name: summary([await one(speech, x) for x in sounds])
        for name, sounds in clips.items()
    }
    Path("results/interrupts.json").write_text(json.dumps(result, indent=2))  # noqa: ASYNC240
    print(json.dumps(result))


if __name__ == "__main__":
    asyncio.run(main())
