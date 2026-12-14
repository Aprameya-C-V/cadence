"""Render 50 unique reservation requests with two Kokoro voices."""

from pathlib import Path

import numpy as np

from benchmarks.transactions import DAYS
from cadence.speech import Speech

ROOT = Path("evidence/corpus")


def prompts():
    for i in range(50):
        n = (2, 3, 15, 50, 8)[i % 5]
        city = ("Delhi", "Mumbai", "Goa", "Chennai", "Hyderabad", "Pune")[i % 6]
        day = DAYS[i % 7]
        yield i, n, city, day, f"Book {n} seats to {city} on {day}."


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True, parents=True)
    s = Speech()
    for i, _n, _city, _day, text in prompts():
        pcm, rate = s.synth(text, (i // 5) % 2)
        src = np.frombuffer(pcm, dtype="<i2")
        x = (
            np.interp(np.arange(0, len(src), rate / 16000), np.arange(len(src)), src)
            / 32768
        )
        np.save(ROOT / f"{i}.npy", np.pad(x.astype(np.float32), (5600, 6400)))
        print(i, flush=True)
