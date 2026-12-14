"""Recognition-aware selection between raw and noise-suppressed audio.

For every mixture the front end produces three candidate signals, raw
(high-pass only), Wiener and spectral subtraction. A selector may look at
acoustic features of the raw pass, or at the recognizer itself, before it
picks one. This benchmark measures whether any selector recovers the gain of
the best single mode without paying for a fixed enhancement choice.

Run:  uv run --no-sync python -m benchmarks.adaptive_dsp
Output: results/adaptive-dsp.json
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.corpus import ROOT as CORPUS
from benchmarks.corpus import prompts
from benchmarks.recognition import errors
from benchmarks.stress import FRAME, mixture
from cadence.booking import parse_details
from cadence.dsp import Frontend
from cadence.speech import Speech

OUT = Path("results/adaptive-dsp.json")
MODES = ("raw", "wiener", "spectral")
KINDS = ("pink", "white", "hum")
SNRS = (20.0, 10.0, 5.0, 0.0, -5.0)
DEV_LIMIT = 25
TAIL = 8000


def setup() -> None:
    global speech
    speech = Speech()


def clean_audio(i: int) -> np.ndarray:
    return np.load(CORPUS / f"{i}.npy").astype(np.float32)


def decode(x: np.ndarray) -> tuple[str, float]:
    """Transcribe and return (text, mean token log probability)."""
    stream = speech.asr.create_stream()
    with speech.decode_lock:
        stream.accept_waveform(16000, x.astype(np.float32))
        stream.accept_waveform(16000, np.zeros(TAIL, dtype=np.float32))
        while speech.asr.is_ready(stream):
            speech.asr.decode_stream(stream)
        result = speech.asr.get_result_all(stream)
    probs = list(result.ys_probs)
    confidence = float(np.mean(probs)) if probs else -10.0
    return result.text.strip().lower(), confidence


def front(mode: str, x: np.ndarray) -> tuple[np.ndarray, dict]:
    """Run one front end frame by frame and aggregate its metric stream."""
    engine = Frontend(mode=mode)
    out = np.zeros(len(x), dtype=np.float32)
    snrs, risks, flux = [], [], []
    for start in range(0, len(x), FRAME):
        frame = x[start : start + FRAME]
        if len(frame) < FRAME:
            frame = np.pad(frame, (0, FRAME - len(frame)))
        audio, metrics = engine.process(frame.astype(np.float32))
        out[start : start + len(audio)] = audio[: len(out) - start]
        if metrics["rms_db"] > -55.0:
            snrs.append(metrics["snr_db"])
            flux.append(metrics["flux"])
        risks.append(bool(metrics["risk"]))
    features = {
        "snr_db": round(float(np.median(snrs)), 2) if snrs else -30.0,
        "flux": round(float(np.mean(flux)), 4) if flux else 0.0,
        "risk": round(sum(risks) / max(len(risks), 1), 3),
    }
    return out, features


def job(args: tuple[int, str, float]) -> dict:
    i, kind, snr = args
    x = mixture(clean_audio(i), kind, snr, seed=i * 100 + int(snr) + 5, lead_s=0)[0]
    x = np.clip(x, -1, 1).astype(np.float32)
    modes = {}
    raw_features = None
    for mode in MODES:
        audio, features = front(mode, x)
        text, confidence = decode(audio)
        if mode == "raw":
            raw_features = features
        fields = parse_details(text, lexicon=True)
        modes[mode] = {
            "text": text,
            "confidence": round(confidence, 4),
            "slots": sum(
                fields.get(key) is not None
                for key in ("destination", "day", "passengers")
            ),
            "fields": {k: str(v) for k, v in fields.items()},
        }
    return {
        "i": i,
        "kind": kind,
        "snr": snr,
        "features": raw_features,
        "modes": modes,
    }


def score(row: dict, mode: str) -> tuple[int, int, bool]:
    _i, n, city, day, _text = PROMPTS[row["i"]]
    text = row["modes"][mode]["text"]
    reference = f"book {n} seats to {city} on {day}".split()
    heard = " ".join(text.replace(".", " ").split()).split()
    fields = parse_details(text, lexicon=True)
    correct = (
        fields.get("destination") == city
        and fields.get("day") == day
        and fields.get("passengers") == n
    )
    return errors(reference, heard), len(reference), correct


def by_confidence(row: dict, modes: tuple[str, ...]) -> str:
    best, pick = None, modes[0]
    for mode in modes:
        value = row["modes"][mode]["confidence"]
        if best is None or value > best:
            best, pick = value, mode
    return pick


def by_confidence_respecting_slots(row: dict, modes: tuple[str, ...]) -> str:
    best, pick = None, modes[0]
    for mode in modes:
        item = row["modes"][mode]
        key = (item["slots"], item["confidence"])
        if best is None or key > best:
            best, pick = key, mode
    return pick


def acoustic_route(row: dict, snr_cut: float, risk_cut: float) -> str:
    features = row["features"]
    if features["snr_db"] < snr_cut or features["risk"] > risk_cut:
        return "wiener"
    return "raw"


PROMPTS = list(prompts())


def summarize(rows: list[dict], picker) -> dict:
    errors_total = words_total = 0
    correct = 0
    picks = Counter()
    for row in rows:
        mode = picker(row)
        picks[mode] += 1
        err, words, ok = score(row, mode)
        errors_total += err
        words_total += words
        correct += int(ok)
    return {
        "n": len(rows),
        "wer": round(errors_total / words_total, 4),
        "fields_correct": correct,
        "pick": dict(picks),
    }


def main() -> None:
    jobs = [
        (i, kind, snr)
        for i in range(len(PROMPTS))
        for kind in KINDS
        for snr in SNRS
    ]
    with ProcessPoolExecutor(4, initializer=setup) as pool:
        rows = list(pool.map(job, jobs, chunksize=6))
        print("decoded", len(rows), flush=True)

    dev = [row for row in rows if row["i"] < DEV_LIMIT]
    test = [row for row in rows if row["i"] >= DEV_LIMIT]

    # Tune the blind acoustic router on the development half only.
    best_rule, best_score = None, -1.0
    for snr_cut in (0.0, 3.0, 6.0, 10.0, 15.0):
        for risk_cut in (0.2, 0.4, 0.6):
            result = summarize(
                dev, lambda row, s=snr_cut, r=risk_cut: acoustic_route(row, s, r)
            )
            value = result["fields_correct"] - result["wer"] * 10
            if value > best_score:
                best_score, best_rule = value, (snr_cut, risk_cut)
    snr_cut, risk_cut = best_rule

    def cascade(row: dict) -> str:
        return by_confidence(row, ("raw", "wiener"))

    def cascade_all(row: dict) -> str:
        return by_confidence(row, MODES)

    def cascade_slots(row: dict) -> str:
        return by_confidence_respecting_slots(row, ("raw", "wiener"))

    def cascade_slots_all(row: dict) -> str:
        return by_confidence_respecting_slots(row, MODES)

    def oracle(row: dict) -> str:
        ranked = []
        for mode in MODES:
            err, _, ok = score(row, mode)
            ranked.append((ok, -err, mode))
        return max(ranked)[2]

    systems = {
        "always_raw": lambda row: "raw",
        "always_wiener": lambda row: "wiener",
        "always_spectral": lambda row: "spectral",
        "acoustic_router": lambda row: acoustic_route(row, snr_cut, risk_cut),
        "cascade_confidence_raw_wiener": cascade,
        "cascade_confidence_all": cascade_all,
        "cascade_slots_confidence_raw_wiener": cascade_slots,
        "cascade_slots_confidence_all": cascade_slots_all,
        "oracle": oracle,
    }
    summary = {
        name: {
            "all": summarize(rows, fn),
            "test": summarize(test, fn),
        }
        for name, fn in systems.items()
    }
    summary["acoustic_router"]["rule"] = {
        "snr_cut_db": snr_cut,
        "risk_cut": risk_cut,
    }
    # Confidence gate: accept raw unless its confidence is below a threshold.
    gate = {}
    for threshold in (-0.5, -0.35, -0.2, -0.1, 0.0):
        fallback = 0
        err_total = words_total = correct = 0
        for row in rows:
            raw = row["modes"]["raw"]
            if raw["confidence"] >= threshold:
                mode = "raw"
            else:
                fallback += 1
                mode = cascade(row)
            err, words, ok = score(row, mode)
            err_total += err
            words_total += words
            correct += int(ok)
        gate[str(threshold)] = {
            "wer": round(err_total / words_total, 4),
            "fields_correct": correct,
            "enhanced_decodes": fallback,
            "n": len(rows),
        }
    summary["confidence_gate"] = gate
    # Signal statistics per condition, so the router rule can be read.
    by_kind = {}
    for kind in KINDS:
        for snr in SNRS:
            subset = [r for r in rows if r["kind"] == kind and r["snr"] == snr]
            if subset:
                by_kind[f"{kind} {snr:g}"] = {
                    "snr_est": round(
                        statistics.median(r["features"]["snr_db"] for r in subset), 2
                    ),
                    "risk": round(
                        statistics.mean(r["features"]["risk"] for r in subset), 3
                    ),
                }
    OUT.write_text(
        json.dumps(
            {"summary": summary, "conditions": by_kind, "rows": rows}, indent=1
        )
    )
    for name in ("always_raw", "always_wiener", "always_spectral", "oracle"):
        print(name, summary[name]["all"])
    print("router rule", summary["acoustic_router"]["rule"])
    print("acoustic_router", summary["acoustic_router"]["all"])
    for name in (
        "cascade_confidence_raw_wiener",
        "cascade_confidence_all",
        "cascade_slots_confidence_raw_wiener",
        "cascade_slots_confidence_all",
    ):
        print(name, summary[name]["all"])
    print("gate", json.dumps(gate))


if __name__ == "__main__":
    main()
