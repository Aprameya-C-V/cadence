"""Paired recognition ablation over generated phrases and deterministic noise."""

import json
import re
from pathlib import Path

import numpy as np

from benchmarks.fixtures import PROMPTS, load
from benchmarks.stress import mixture, run_frontend
from cadence.speech import Listener, Speech


def errors(target, output):
    previous = list(range(len(output) + 1))
    for i, word in enumerate(target):
        current = [i + 1]
        for j, other in enumerate(output):
            current.append(
                min(
                    previous[j + 1] + 1,
                    current[j] + 1,
                    previous[j] + int(word != other),
                )
            )
        previous = current
    return previous[-1]


def run():
    listener = Listener(Speech())
    rows = []
    for i, prompt in enumerate(PROMPTS):
        x = load(i)
        target = re.findall(r"[a-z]+", prompt.lower())
        for snr in [None, 20, 10, 5, 0, -5]:
            noisy = x if snr is None else mixture(x, "pink", snr, seed=i, lead_s=0)[0]
            noisy = np.clip(noisy, -1, 1).astype(np.float32)
            for mode in ("raw", "wiener", "spectral"):
                clean, _ = run_frontend(mode, noisy)
                listener.decode(clean)
                words = listener.finish().split()
                rows.append(
                    dict(
                        prompt=prompt,
                        mode=mode,
                        snr=snr,
                        transcript=" ".join(words),
                        words=len(target),
                        errors=errors(target, words),
                    )
                )
        print(i, len(rows), flush=True)
    Path("results/recognition.json").write_text(json.dumps(rows, indent=2))
    for m in ("raw", "wiener", "spectral"):
        samples = [r for r in rows if r["mode"] == m and r["snr"] is not None]
        print(m, sum(r["errors"] for r in samples) / sum(r["words"] for r in samples))


if __name__ == "__main__":
    run()
