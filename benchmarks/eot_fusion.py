"""Do Cadence's context features add anything to published detectors?

EOT-Bench ships every model's raw scores, so a second stage can be fitted on top
of one without running it: a boosted-tree model over the detector's score plus
Cadence's pause, word and pitch features. Every score is out of fold.

The control matters. A second stage is fitted on benchmark turns, which the
published detector was not, so each detector is also refitted with silence
length only. Only the gap between "+ silence" and "+ Cadence" is credited to
Cadence's features.

Run after benchmarks.eot:
  uv run --no-sync --with pyarrow --with pandas --with soundfile --with matplotlib \
      --with seaborn --with scikit-learn --with python-dotenv \
      python -m benchmarks.eot_fusion
"""

from __future__ import annotations

import json
import pickle
import shutil

import numpy as np

from benchmarks import eot
from cadence.eot_model import features

RUN = eot.RUN.with_name("eot-fusion")
OUT = eot.OUT / "fusion"
DETECTORS = {
    "SmartTurn v3.2": "smart_turn_audio_adapter__cb4f57229a",
    "LiveKit v1.1-mini": "live_kit_turn_detector_mini_adapter__86671b0895",
    "LiveKit v1.1": "live_kit_turn_detector_adapter__turn_detector_v1.1",
}
KEY = ["id", "span_index", "timestamp"]


def context(frame, turns) -> np.ndarray:
    """Cadence features for every grid row, in frame order."""
    seen: dict[tuple, int] = {}
    rows = []
    for ident, index, silence in zip(
        frame.id, frame.span_index, frame.silence_dur, strict=True
    ):
        k = seen.get((ident, index), 0)
        seen[ident, index] = k + 1
        turn = turns[ident]
        span = turn["spans"][index]
        holds = [turn["spans"][j]["duration"] for j in turn["spans"] if j < index]
        rows.append(
            features(
                span["texts"][k],
                float(silence),
                span["tail"],
                holds,
                span["start"] - turn["onset"],
                turn["question"],
            )
        )
    return np.stack(rows)


def classifier():
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.04,
        max_leaf_nodes=15,
        min_samples_leaf=200,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=0,
    )


def out_of_fold(x, y, weight, fold) -> np.ndarray:
    out = np.zeros(len(y))
    for held in range(eot.FOLDS):
        train = fold != held
        model = classifier().fit(x[train], y[train], sample_weight=weight[train])
        out[~train] = model.predict_proba(x[~train])[:, 1]
    return out


def add_run(target, reference, run_id, name, frame, values) -> None:
    """Write one model's predictions and metrics where the harness looks."""
    directory = target / run_id
    directory.mkdir()
    frame.assign(p_eot=values).to_parquet(directory / "predictions.parquet")
    manifest = dict(reference, model_run_id=run_id, display_name=name)
    manifest["model"] = {"display_name": name, "adapter_id": run_id}
    manifest.pop("score_point", None)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    eot.harness(
        "compute-metrics",
        "--predictions",
        str((directory / "predictions.parquet").resolve()),
        "--output-dir",
        str((directory / "metrics").resolve()),
    )


def main() -> None:
    import pandas as pd

    frame = pd.read_parquet(eot.GRID)
    turns = pickle.loads(eot.CACHE.read_bytes())
    for (ident, index), group in frame.groupby(["id", "span_index"]):
        turns[ident]["spans"][index]["duration"] = float(group.silence_dur.max())
    ours = context(frame, turns)
    y = (frame.label == "eot").to_numpy().astype(int)
    weight = 1 / frame.groupby(["id", "span_index"]).timestamp.transform("size")
    weight = weight.to_numpy()
    fold = np.array([eot.fold_of(i) for i in frame.id])
    silence = frame.silence_dur.to_numpy()[:, None]

    def key(table):
        return table.assign(timestamp=table.timestamp.round(3)).set_index(KEY)

    wanted = key(frame).index
    scores = {"Cadence trees": out_of_fold(ours, y, weight, fold)}
    for name, directory in DETECTORS.items():
        table = key(pd.read_parquet(eot.SPANS / directory / "predictions.parquet"))
        p = table.p_eot.reindex(wanted).to_numpy()[:, None]
        print(name, "rows without a score:", int(np.isnan(p).sum()), flush=True)
        scores[f"{name} + silence"] = out_of_fold(
            np.hstack([p, silence]), y, weight, fold
        )
        scores[f"{name} + Cadence"] = out_of_fold(
            np.hstack([p, ours]), y, weight, fold
        )

    target = RUN / eot.SPANS.parent.name / "en"
    if RUN.exists():
        shutil.rmtree(RUN)
    shutil.copytree(
        eot.SPANS, target, ignore=shutil.ignore_patterns("comparison")
    )
    reference = json.loads((eot.GRID.parent / "manifest.json").read_text())
    for number, (name, values) in enumerate(scores.items()):
        add_run(target, reference, f"fusion_{number}", name, frame, values)
    eot.harness("compare-models", str(target.resolve()))
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(target / "comparison/report.md", OUT / "report.md")


if __name__ == "__main__":
    main()
