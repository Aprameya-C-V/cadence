"""Fit and score the SmartTurn + Cadence end-of-turn detector we actually run.

Unlike ``eot_fusion``, which builds on published scores, this runs the same CPU
model the runtime loads, on the audio heard up to each grid time, then fits the
boosted trees on top and saves them for live use.

Run after benchmarks.eot:
  uv run --no-sync --with pyarrow --with pandas --with soundfile \
      --with matplotlib --with seaborn --with scikit-learn \
      --with python-dotenv python -m benchmarks.eot_smart
"""

from __future__ import annotations

import io
import json
import multiprocessing as mp
import pickle
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks import eot, eot_fusion
from cadence.smart_turn import SR, SmartTurn

CACHE = eot.DATA / "smart_scores.pkl"
RUN = eot.RUN.with_name("eot-smart")
OUT = eot.OUT / "smart"
TREES = Path("cadence/fused_trees.json")


def setup() -> None:
    global model
    model = SmartTurn()


def decode(data: bytes) -> np.ndarray:
    import soundfile as sf

    audio, rate = sf.read(io.BytesIO(data), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SR:
        positions = np.arange(0, len(audio), rate / SR)
        audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def score_row(job: tuple[str, bytes, list[float]]) -> tuple[str, list[float]]:
    ident, data, times = job
    audio = decode(data)
    return ident, [model(audio[: int(t * SR)]) for t in times]


def smart_scores(frame) -> np.ndarray:
    times = {i: g.timestamp.tolist() for i, g in frame.groupby("id", sort=False)}
    if CACHE.exists():
        done = pickle.loads(CACHE.read_bytes())
    else:
        done = {}
        jobs = ((r["id"], r["audio"], times[r["id"]]) for r in eot.rows())
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(8, mp_context=context, initializer=setup) as pool:
            for ident, values in pool.map(score_row, jobs, chunksize=4):
                done[ident] = values
                if len(done) % 200 == 0:
                    print("scored", len(done), flush=True)
        CACHE.write_bytes(pickle.dumps(done))
    out = np.zeros(len(frame))
    for ident, positions in frame.groupby("id", sort=False).indices.items():
        out[positions] = done[ident]
    return out


def export(model) -> None:
    """Save the trees as plain arrays so the runtime needs no scikit-learn."""
    trees = []
    for (predictor,) in model._predictors:
        n = predictor.nodes
        trees.append(
            {
                "feature": [int(v) for v in n["feature_idx"]],
                "threshold": [float(v) for v in n["num_threshold"]],
                "left": [int(v) for v in n["left"]],
                "right": [int(v) for v in n["right"]],
                "leaf": [int(v) for v in n["is_leaf"]],
                "value": [float(v) for v in n["value"]],
            }
        )
    base = float(np.ravel(model._baseline_prediction)[0])
    TREES.write_text(json.dumps({"base": base, "trees": trees}, separators=(",", ":")))


def main() -> None:
    import pandas as pd

    frame = pd.read_parquet(eot.GRID)
    turns = pickle.loads(eot.CACHE.read_bytes())
    for (ident, index), group in frame.groupby(["id", "span_index"]):
        turns[ident]["spans"][index]["duration"] = float(group.silence_dur.max())
    p = smart_scores(frame)
    published = frame.p_eot.to_numpy()
    agree = np.mean((p > 0.5) == (published > 0.5))
    print(f"correlation with published {np.corrcoef(p, published)[0, 1]:.3f}")
    print(f"same side of 0.5: {agree:.1%}", flush=True)

    ours = eot_fusion.context(frame, turns)
    x = np.hstack([p[:, None], ours])
    y = (frame.label == "eot").to_numpy().astype(int)
    size = frame.groupby(["id", "span_index"]).timestamp.transform("size")
    weight = 1 / size.to_numpy()
    fold = np.array([eot.fold_of(i) for i in frame.id])
    silence = frame.silence_dur.to_numpy()[:, None]
    scores = {
        "SmartTurn CPU": p,
        "SmartTurn CPU + silence": eot_fusion.out_of_fold(
            np.hstack([p[:, None], silence]), y, weight, fold
        ),
        "SmartTurn CPU + Cadence": eot_fusion.out_of_fold(x, y, weight, fold),
    }
    export(eot_fusion.classifier().fit(x, y, sample_weight=weight))

    target = RUN / eot.SPANS.parent.name / "en"
    if RUN.exists():
        shutil.rmtree(RUN)
    shutil.copytree(eot.SPANS, target, ignore=shutil.ignore_patterns("comparison"))
    reference = json.loads((eot.GRID.parent / "manifest.json").read_text())
    for number, (name, values) in enumerate(scores.items()):
        eot_fusion.add_run(target, reference, f"smart_{number}", name, frame, values)
    eot.harness("compare-models", str(target.resolve()))
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(target / "comparison/report.md", OUT / "report.md")


if __name__ == "__main__":
    main()
