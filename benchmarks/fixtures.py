"""Generate local paired speech fixtures with no microphone or personal recordings."""

import json
import wave
from pathlib import Path

import numpy as np

from cadence.speech import Speech

PROMPTS = [
    "Book fifteen seats to Delhi on Tuesday.",
    "Actually Mumbai on Friday.",
    "Confirm.",
    "Book fifty seats to Delhi on Tuesday.",
    "Cancel.",
    "Repeat.",
]
ROOT = Path("evidence/travel")


def load(i):
    with wave.open(str(ROOT / f"{i}.wav"), "rb") as f:
        return (
            np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32)
            / 32768
        )


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    s = Speech()
    for i, text in enumerate(PROMPTS):
        data, rate = s.synth(text, 1)
        samples = np.frombuffer(data, dtype="<i2")
        pcm = np.interp(
            np.arange(0, len(samples), rate / 16000), np.arange(len(samples)), samples
        ).astype("<i2")
        with wave.open(str(ROOT / f"{i}.wav"), "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", ""))
            f.writeframes(bytes(16000) + pcm.tobytes() + bytes(32000))
    (ROOT / "prompts.json").write_text(json.dumps(PROMPTS))
