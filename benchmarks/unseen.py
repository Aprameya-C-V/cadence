"""Held-out evaluation on destinations and templates the lexicon never saw.

The phonetic matcher and its thresholds were developed against the six
destinations in the original corpus. These sets use the six other destinations
in the booking vocabulary with phrasings the recogniser never heard. Thresholds
are frozen: nothing here tunes the matcher.

Two sets exist. "heldout" was used once to expose a slot-markup gap (the slot
finder only split on "to"), so after that repair it is no longer clean.
"confirm" uses different phrasings and was generated after the repair, so it is
the set to quote. Both are reported.

Run:  uv run --no-sync python -m benchmarks.unseen --set heldout
      uv run --no-sync python -m benchmarks.unseen --set confirm
Output: evidence/unseen*/*.npy, results/unseen*.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.stress import mixture
from benchmarks.transactions import DAYS
from cadence.booking import parse_details
from cadence.eval import bootstrap_ci, corpus_wer
from cadence.eval import score as eval_score
from cadence.lexicon import match as lexicon_match
from cadence.speech import Listener, Speech

CITIES = ("Ahmedabad", "Bengaluru", "Jaipur", "Kochi", "Kolkata", "Lucknow")
COUNTS = (4, 12, 25, 60)
CONDITIONS = (("clean", None), ("pink10", 10.0))
HELDOUT = (
    "Book {n} seats to {city} on {day}.",
    "I need {n} tickets for {city} on {day}.",
    "Reserve {n} seats to {city} for {day}.",
    "Can you book {n} seats to {city} on {day}?",
)
CONFIRM = (
    "Get me {n} seats to {city} on {day}.",
    "I would like {n} seats for {city} on {day}.",
    "We are {n} people travelling to {city} on {day}.",
)
SETS = {
    "heldout": (HELDOUT, Path("evidence/unseen"), Path("results/unseen.json")),
    "confirm": (CONFIRM, Path("evidence/unseen2"), Path("results/unseen-confirm.json")),
}


def prompts(templates):
    for i, city in enumerate(CITIES):
        for t, template in enumerate(templates):
            n = COUNTS[(i + t) % len(COUNTS)]
            day = DAYS[(i * 2 + t) % len(DAYS)]
            text = template.format(n=n, city=city, day=day)
            yield i * len(templates) + t, n, city, day, t, text


def build(root: Path, templates) -> None:
    root.mkdir(parents=True, exist_ok=True)
    speech = Speech()
    for i, _n, _city, _day, _t, text in prompts(templates):
        pcm, rate = speech.synth(text, i % 2)
        samples = np.frombuffer(pcm, dtype="<i2")
        resampled = (
            np.interp(
                np.arange(0, len(samples), rate / 16000),
                np.arange(len(samples)),
                samples,
            )
            / 32768
        ).astype(np.float32)
        np.save(root / f"{i}.npy", np.pad(resampled, (5600, 6400)))
        print("built", i, text, flush=True)


def evaluate(root: Path, out: Path, templates) -> None:
    listener = Listener(Speech())
    rows = []
    for i, n, city, day, template, text in prompts(templates):
        x = np.load(root / f"{i}.npy").astype(np.float32)
        for label, snr in CONDITIONS:
            noisy = (
                x
                if snr is None
                else mixture(x, "pink", snr, seed=i * 13 + 5, lead_s=0)[0]
            )
            pcm = (np.clip(noisy, -1, 1) * 32767).astype("<i2").tobytes()
            listener.reset()
            for start in range(0, len(pcm), 1024):
                frame = pcm[start : start + 1024]
                if len(frame) < 1024:
                    frame = frame + b"\x00" * (1024 - len(frame))
                listener.feed(frame)
            heard = listener.finish()
            plain = parse_details(heard)
            tuned = parse_details(heard, lexicon=True)
            spotted = lexicon_match(heard)
            fields = (
                tuned.get("destination") == city
                and tuned.get("day") == day
                and tuned.get("passengers") == n
            )
            matched = "none"
            if spotted is not None:
                matched = "correct" if spotted.destination == city else "wrong"
            rows.append(
                {
                    "i": i,
                    "template": template,
                    "noise": label,
                    "reference": text,
                    "text": heard,
                    "city": city,
                    "day": day,
                    "n": n,
                    "plain_city": plain.get("destination") == city,
                    "tuned_city": tuned.get("destination") == city,
                    "lexicon": spotted.destination if spotted else None,
                    "score": spotted.score if spotted else None,
                    "margin": spotted.margin if spotted else None,
                    "matched": matched,
                    "fields": fields,
                    "wer": round(eval_score(text, heard).rate, 4),
                }
            )
            print(label, i, matched, heard, flush=True)

    summary = {}
    for label, _snr in CONDITIONS:
        subset = [row for row in rows if row["noise"] == label]
        clusters = [
            [float(row["fields"]) for row in subset if row["i"] == i]
            for i in sorted({row["i"] for row in subset})
        ]
        by_template = {}
        for t in sorted({row["template"] for row in subset}):
            group = [row for row in subset if row["template"] == t]
            by_template[str(t)] = {
                "n": len(group),
                "fields_correct": sum(row["fields"] for row in group),
                "matched_correct": sum(row["matched"] == "correct" for row in group),
                "matched_none": sum(row["matched"] == "none" for row in group),
            }
        summary[label] = {
            "n": len(subset),
            "fields_correct": sum(row["fields"] for row in subset),
            "fields_ci": bootstrap_ci(clusters, iterations=2000, seed=11),
            "plain_city": sum(row["plain_city"] for row in subset),
            "tuned_city": sum(row["tuned_city"] for row in subset),
            "matched_correct": sum(row["matched"] == "correct" for row in subset),
            "matched_wrong": sum(row["matched"] == "wrong" for row in subset),
            "matched_none": sum(row["matched"] == "none" for row in subset),
            "wer": corpus_wer([(row["reference"], row["text"]) for row in subset])["wer"],
            "by_template": by_template,
        }
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps({label: {k: v for k, v in summary[label].items() if k != "by_template"} for label in summary}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", default="heldout", choices=sorted(SETS))
    args = parser.parse_args()
    templates, root, out = SETS[args.set]
    if not (root / "0.npy").exists():
        build(root, templates)
    evaluate(root, out, templates)


if __name__ == "__main__":
    main()
