"""Rescore saved transcripts with normalized word error.

The first engine comparison compared transcripts against a digit reference
while the engines spelled numbers out, so every number counted as a word
error. The DSP ablation was not affected because its reference came from the
same spoken text. This script recomputes word error for every saved result file
with cadence.eval and leaves the originals untouched for auditability.

Run:  uv run --no-sync python -m benchmarks.rescore
Output: results/engines-rescored.json, results/recognition-rescored.json,
        results/adaptive-dsp-rescored.json
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from benchmarks.corpus import prompts
from benchmarks.engines import CONDITIONS
from cadence.eval import cer, corpus_wer, score, utterance_wer

RESULTS = Path("results")


def reference(row: dict) -> str:
    expected = row["expected"]
    return f"book {expected['n']} seats to {expected['city']} on {expected['day']}"


def engines() -> None:
    data = json.loads((RESULTS / "engines.json").read_text())
    rows = data["rows"]
    summary = {}
    for engine in sorted({row["engine"] for row in rows}):
        for label, _snr in CONDITIONS:
            subset = [
                row
                for row in rows
                if row["engine"] == engine and row["noise"] == label
            ]
            if not subset:
                continue
            pairs = [(reference(row), row["text"]) for row in subset]
            summary[f"{engine} {label}"] = {
                **corpus_wer(pairs),
                "n": len(subset),
                "utterance_wer": round(
                    statistics.mean(utterance_wer(a, b) for a, b in pairs), 4
                ),
                "cer": round(statistics.mean(cer(a, b) for a, b in pairs), 4),
                "fields_correct": sum(
                    row["tuned_city"] and row["day"] and row["count"]
                    for row in subset
                ),
                "failures": sum(1 for row in subset if row["failure"]),
            }
    per_row = [
        {
            "engine": row["engine"],
            "i": row["i"],
            "noise": row["noise"],
            "reference": reference(row),
            "text": row["text"],
            "wer": round(utterance_wer(reference(row), row["text"]), 4),
            "cer": round(cer(reference(row), row["text"]), 4),
        }
        for row in rows
    ]
    (RESULTS / "engines-rescored.json").write_text(
        json.dumps({"summary": summary, "rows": per_row}, indent=2)
    )
    for key in sorted(summary):
        item = summary[key]
        print(
            f"engine {key:38s} wer {item['wer']:.4f} utt {item['utterance_wer']:.4f} "
            f"cer {item['cer']:.4f} S {item['substitutions']} I {item['insertions']} "
            f"D {item['deletions']} fields {item['fields_correct']}/{item['n']}"
        )


def recognition() -> None:
    rows = json.loads((RESULTS / "recognition.json").read_text())
    summary = {}
    for mode in sorted({row["mode"] for row in rows}):
        for label, condition in (("noisy", lambda row: row["snr"] is not None), ("clean", lambda row: row["snr"] is None)):
            subset = [row for row in rows if row["mode"] == mode and condition(row)]
            if not subset:
                continue
            pairs = [(row["prompt"], row["transcript"]) for row in subset]
            summary[f"{mode} {label}"] = {
                **corpus_wer(pairs),
                "n": len(subset),
                "cer": round(statistics.mean(cer(a, b) for a, b in pairs), 4),
                "previous_wer": round(
                    sum(row["errors"] for row in subset)
                    / max(sum(row["words"] for row in subset), 1),
                    4,
                ),
            }
    (RESULTS / "recognition-rescored.json").write_text(
        json.dumps({"summary": summary}, indent=2)
    )
    for mode in sorted(summary):
        item = summary[mode]
        print(
            f"recognition {mode:9s} wer {item['wer']:.4f} (was {item['previous_wer']:.4f}) "
            f"S {item['substitutions']} I {item['insertions']} D {item['deletions']}"
        )


def dsp() -> None:
    data = json.loads((RESULTS / "adaptive-dsp.json").read_text())
    rows = data["rows"]
    catalogue = list(prompts())

    def reference_for(row: dict) -> str:
        i, n, city, day, _text = catalogue[row["i"]]
        return f"book {n} seats to {city} on {day}"

    def fields(row: dict, mode: str) -> bool:
        i, n, city, day, _text = catalogue[row["i"]]
        parsed = row["modes"][mode]["fields"]
        return (
            parsed.get("destination") == city
            and parsed.get("day") == day
            and parsed.get("passengers") == str(n)
        )

    def by_confidence(row: dict, modes) -> str:
        return max(modes, key=lambda mode: row["modes"][mode]["confidence"])

    def by_slots(row: dict, modes) -> str:
        return max(
            modes,
            key=lambda mode: (
                row["modes"][mode]["slots"],
                row["modes"][mode]["confidence"],
            ),
        )

    def oracle(row: dict) -> str:
        return max(
            ("raw", "wiener", "spectral"),
            key=lambda mode: (
                fields(row, mode),
                -score(reference_for(row), row["modes"][mode]["text"]).errors,
            ),
        )

    systems = {
        "always_raw": lambda row: "raw",
        "always_wiener": lambda row: "wiener",
        "always_spectral": lambda row: "spectral",
        "acoustic_router": lambda row: "wiener",
        "cascade_confidence_raw_wiener": lambda row: by_confidence(
            row, ("raw", "wiener")
        ),
        "cascade_confidence_all": lambda row: by_confidence(
            row, ("raw", "wiener", "spectral")
        ),
        "cascade_slots_confidence_raw_wiener": lambda row: by_slots(
            row, ("raw", "wiener")
        ),
        "cascade_slots_confidence_all": lambda row: by_slots(
            row, ("raw", "wiener", "spectral")
        ),
        "oracle": oracle,
    }

    def summarize(subset, picker) -> dict:
        errors = words = correct = 0
        for row in subset:
            mode = picker(row)
            counts = score(reference_for(row), row["modes"][mode]["text"])
            errors += counts.errors
            words += counts.reference_length
            correct += int(fields(row, mode))
        return {
            "n": len(subset),
            "wer": round(errors / words, 4),
            "fields_correct": correct,
        }

    test = [row for row in rows if row["i"] >= 25]
    summary = {
        name: {"all": summarize(rows, fn), "test": summarize(test, fn)}
        for name, fn in systems.items()
    }
    for name in summary:
        previous = data["summary"][name]["all"]["wer"]
        summary[name]["all"]["previous_wer"] = previous
    (RESULTS / "adaptive-dsp-rescored.json").write_text(
        json.dumps({"summary": summary}, indent=2)
    )
    for name in summary:
        item = summary[name]["all"]
        print(
            f"dsp {name:36s} wer {item['wer']:.4f} (was {item['previous_wer']:.4f}) "
            f"fields {item['fields_correct']}/{item['n']} "
            f"test fields {summary[name]['test']['fields_correct']}"
        )


def main() -> None:
    engines()
    recognition()
    dsp()


if __name__ == "__main__":
    main()
