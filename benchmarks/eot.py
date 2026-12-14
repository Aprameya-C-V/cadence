"""Score Cadence endpointing on LiveKit EOT-Bench (English).

The harness repo ships the span set and every other model's predictions, so
Cadence is scored on exactly the same decision points and then compared with
the official ``compare-models`` code. No hosted service is called.

Causality: at time t a strategy sees only audio before t, the streaming
recogniser's partial transcript of that audio, earlier silences of the same
turn and the previous agent message. The dataset's word timings are not used.

Strategies
  fixed, vad, adaptive  the shipped ``cadence.turns.Endpoint`` rules, turned
                        into a score of silence / (SPAN * chosen delay)
  learned               logistic regression, scored out-of-fold (see ``fold_of``), so
                        each turn is scored by a model that never saw it

Setup (once): clone livekit/eot-bench into external/eot-bench and put the two
English parquet files in external/eot-data.

Run:  uv run --no-sync --with pyarrow --with pandas --with soundfile \
          python -m benchmarks.eot
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import multiprocessing as mp
import pickle
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cadence.eot_model import NAMES, SR, features, fit, predict, tail_features
from cadence.turns import Endpoint

HARNESS = Path("external/eot-bench")
DATA = Path("external/eot-data")
CACHE = DATA / "features.pkl"
SPANS = HARNESS / "output/livekit__eot-bench-data__validation__min_silence_100ms/en"
GRID = SPANS / "smart_turn_audio_adapter__cb4f57229a/predictions.parquet"
RUN = Path("external/eot-run")
WEIGHTS = Path("cadence/eot_weights.json")
OUT = Path("results/eot")
FOLDS = 5
# A rule's score reaches 1 after SPAN delays, so the policy sweep can make it
# wait up to 3 s for the 500 ms rule, as the VAD baseline can.
SPAN = 6


def setup() -> None:
    global speech
    import sherpa_onnx as so

    from cadence.speech import ASR

    def file(name):
        return str(min(ASR.glob(name + "*.onnx"), key=lambda p: "int8" not in p.name))

    speech = so.OnlineRecognizer.from_transducer(
        tokens=str(ASR / "tokens.txt"),
        encoder=file("encoder"),
        decoder=file("decoder"),
        joiner=file("joiner"),
        num_threads=1,
    )


def extract(job: tuple[dict, dict]) -> tuple[str, dict]:
    """Transcribe one turn causally and record what was known at each grid time."""
    import soundfile as sf

    row, grid = job
    audio, rate = sf.read(io.BytesIO(row["audio"]), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != SR:
        positions = np.arange(0, len(audio), rate / SR)
        audio = np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)
    stream = speech.create_stream()
    partials = []  # (end time of audio seen, transcript)
    for start in range(0, len(audio), 512):
        chunk = audio[start : start + 512]
        stream.accept_waveform(SR, chunk)
        while speech.is_ready(stream):
            speech.decode_stream(stream)
        partials.append(((start + len(chunk)) / SR, speech.get_result(stream).lower()))
    ends = np.array([end for end, _ in partials])

    def heard(t: float) -> str:
        i = int(np.searchsorted(ends, t + 1e-6, side="right")) - 1
        return partials[i][1].strip() if i >= 0 else ""

    spans = {}
    for index, (start, points) in grid.items():
        spans[index] = {
            "start": start,
            "tail": tail_features(audio[: int(start * SR)]),
            "texts": [heard(t) for t in points],
        }
    loud = np.flatnonzero(np.abs(audio) > 0.02)
    onset = float(loud[0] / SR) if len(loud) else 0.0
    messages = row["messages"] or []
    if isinstance(messages, str):
        messages = ast.literal_eval(messages)
    previous = next(
        (m["content"] for m in reversed(messages) if m["role"] == "assistant"), ""
    )
    return row["id"], {"spans": spans, "onset": onset, "question": "?" in previous}


def rows():
    import pyarrow.parquet as pq

    for path in sorted(DATA.glob("en-*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            64, columns=["id", "audio", "messages"]
        ):
            for row in batch.to_pylist():
                row["audio"] = row["audio"]["bytes"]
                yield row


def extract_all(frame) -> dict:
    if CACHE.exists():
        return pickle.loads(CACHE.read_bytes())
    grid: dict[str, dict] = {}
    for (ident, index), group in frame.groupby(["id", "span_index"], sort=False):
        start = float(group.timestamp.iloc[0] - group.silence_dur.iloc[0])
        grid.setdefault(ident, {})[int(index)] = (start, group.timestamp.tolist())
    done = {}
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(6, mp_context=context, initializer=setup) as pool:
        jobs = ((row, grid[row["id"]]) for row in rows() if row["id"] in grid)
        for ident, value in pool.map(extract, jobs, chunksize=4):
            done[ident] = value
            if len(done) % 200 == 0:
                print("transcribed", len(done), flush=True)
    CACHE.write_bytes(pickle.dumps(done))
    return done


def fold_of(ident: str) -> int:
    """Keep related turns in one fold, as far as the ids record the relation.

    General ids are ``en__<call>_<n>__user_turn_<k>``: grouped by ``<call>``.
    Short turns are ``short-v4-validation-<source>-p<pause>``: grouped by source.
    Accented ids carry no grouping, so each turn stands alone.
    """
    if ident.startswith("en__"):
        group = ident.split("__")[1].split("_")[0]
    else:
        group = ident.rsplit("-p", 1)[0]
    return int(hashlib.sha256(group.encode()).hexdigest(), 16) % FOLDS


def score(frame, turns: dict) -> dict[str, np.ndarray]:
    """Return one score per grid row for every strategy, in frame order."""
    n = len(frame)
    out = {name: np.zeros(n) for name in ("fixed", "vad", "adaptive", "learned")}
    matrix = np.zeros((n, len(NAMES)), dtype=np.float32)
    ident_list = frame.id.to_numpy()
    index_list = frame.span_index.to_numpy()
    silence = frame.silence_dur.to_numpy()
    position: dict[tuple, int] = {}
    for i in range(n):
        ident, index = ident_list[i], int(index_list[i])
        k = position.get((ident, index), 0)
        position[ident, index] = k + 1
        turn = turns[ident]
        span = turn["spans"][index]
        text = span["texts"][k]
        # Earlier silences of this turn ended with the speaker resuming.
        holds = [
            turn["spans"][j]["duration"] for j in sorted(turn["spans"]) if j < index
        ]
        for name in ("fixed", "vad", "adaptive"):
            endpoint = Endpoint(name)
            for pause in holds:
                endpoint.observe_pause(pause * 1000)
            delay = endpoint.delay_ms(text)
            out[name][i] = min(1.0, silence[i] * 1000 / (SPAN * delay))
        matrix[i] = features(
            text,
            float(silence[i]),
            span["tail"],
            holds,
            span["start"] - turn["onset"],
            turn["question"],
        )
    y = (frame.label == "eot").to_numpy().astype(float)
    size = frame.groupby(["id", "span_index"]).timestamp.transform("size")
    weight = 1 / size.to_numpy()
    fold = np.array([fold_of(ident) for ident in ident_list])
    for held in range(FOLDS):
        train = fold != held
        beta = fit(matrix[train], y[train], weight[train])
        out["learned"][~train] = predict(beta, matrix[~train])
    final = fit(matrix, y, weight)
    WEIGHTS.write_text(
        json.dumps({"features": NAMES, "weights": [round(float(b), 6) for b in final]})
    )
    return out


def harness(*args: str) -> None:
    subprocess.run(
        [sys.executable, "-m", "eot_harness", *args],
        cwd=HARNESS,
        check=True,
        stdout=subprocess.DEVNULL,
    )


def publish(frame, scores: dict[str, np.ndarray]) -> None:
    """Lay out runs the way the harness expects and call its comparison."""
    target = RUN / SPANS.parent.name / "en"
    if RUN.exists():
        shutil.rmtree(RUN)
    shutil.copytree(SPANS, target, ignore=shutil.ignore_patterns("comparison"))
    reference = json.loads((GRID.parent / "manifest.json").read_text())
    for name, values in scores.items():
        directory = target / f"cadence_{name}"
        directory.mkdir()
        frame.assign(p_eot=values).to_parquet(directory / "predictions.parquet")
        label = f"Cadence {name}"
        manifest = dict(reference, model_run_id=directory.name, display_name=label)
        manifest.update(adapter="benchmarks.eot", adapter_id=directory.name)
        manifest["model"] = {
            "adapter": "benchmarks.eot",
            "adapter_id": directory.name,
            "inference_interval": 0.1,
            "transcript_lag": 0.0,
            "display_name": label,
        }
        manifest.pop("score_point", None)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
        harness(
            "compute-metrics",
            "--predictions",
            str((directory / "predictions.parquet").resolve()),
            "--output-dir",
            str((directory / "metrics").resolve()),
        )
    harness("compare-models", str(target.resolve()))
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (target / "comparison").iterdir():
        shutil.copy(path, OUT / path.name)
    summarize((OUT / "report.md").read_text())


def summarize(report: str) -> None:
    """Keep the two headline tables (all cohorts) as JSON for the dashboard."""
    models: dict[str, dict] = {}
    head = report.split("## Operating Points")[0]
    for marker, keys in (
        ("## Best Cutoff Rate at Latency Budget", ("cutoff_300ms", "cutoff_600ms")),
        ("## Best Latency at Cutoff Budget", ("latency_5pct", "latency_10pct")),
    ):
        table = head.split(marker)[1].split("\n## ")[0]
        for line in table.splitlines():
            cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
            if len(cells) == 3 and cells[0] not in ("Model", "---"):
                models.setdefault(cells[0], {}).update(zip(keys, cells[1:], strict=True))
    rows = [{"model": name, **values} for name, values in models.items()]
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))


def main() -> None:
    import pandas as pd

    frame = pd.read_parquet(GRID)
    turns = extract_all(frame)
    last = frame.groupby(["id", "span_index"]).agg(
        start=("timestamp", "first"), silence=("silence_dur", "max")
    )
    for (ident, index), row in last.iterrows():
        turns[ident]["spans"][int(index)]["duration"] = float(row.silence)
    publish(frame, score(frame, turns))


if __name__ == "__main__":
    main()
