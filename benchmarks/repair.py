"""Measure one extra spoken city code only when a complete destination is missing."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from benchmarks.corpus import prompts
from cadence.booking import CITY_CODES, Booking
from cadence.speech import Listener, Speech


def main():
    speech = Speech()
    listener = Listener(speech)
    replies = {}
    for phrase, city in CITY_CODES.items():
        for speaker in (0, 1):
            data, rate = speech.synth(phrase, speaker)
            samples = np.frombuffer(data, dtype="<i2")
            x = (
                np.interp(
                    np.arange(0, len(samples), rate / 16000),
                    np.arange(len(samples)),
                    samples,
                )
                / 32768
            )
            listener.decode(np.pad(x.astype(np.float32), (5600, 6400)))
            replies[f"{city}-{speaker}"] = listener.finish()
    expected = {i: (n, city, day) for i, n, city, day, _ in prompts()}
    checks = {}
    for n, _, day in sorted(set(expected.values())):
        key = f"{n}-{day}"
        if key in checks:
            continue
        data, rate = speech.synth(f"Confirm {n} {day}.", 0)
        samples = np.frombuffer(data, dtype="<i2")
        x = (
            np.interp(
                np.arange(0, len(samples), rate / 16000),
                np.arange(len(samples)),
                samples,
            )
            / 32768
        )
        listener.decode(np.pad(x.astype(np.float32), (5600, 6400)))
        checks[key] = listener.finish()
    score(replies, checks)


def score(replies, checks):
    expected = {i: (n, city, day) for i, n, city, day, _ in prompts()}
    comparison = {}
    for policy in ("simple", "challenge"):
        outcomes = Counter()
        comparison[policy] = outcomes
        for line in Path("results/matrix.jsonl").read_text().splitlines():
            row = json.loads(line)
            n, city, day = expected[row["i"]]
            with Booking() as b:
                b.handle(row["text"] or "unclear", risk=row["risk"])
                state = b.state()
                if (
                    row["risk"]
                    or state["destination"]
                    or not state["passengers"]
                    or not state["day"]
                ):
                    continue
                response = replies[f"{city}-{(row['i'] // 5) % 2}"]
                b.handle(response or "unclear")
                # Isolate authorization policy on identical recognition outputs.
                if policy == "simple":
                    b._challenge = False
                b.ack()
                b.handle(
                    "confirm"
                    if policy == "simple"
                    else (checks[f"{n}-{day}"] or "unclear")
                )
                s = b.state()
                correct = (s["passengers"], s["destination"], s["day"]) == (
                    n,
                    city,
                    day,
                )
                outcomes[
                    "unresolved"
                    if not s["count"]
                    else "correct"
                    if correct
                    else "wrong"
                ] += 1
    print(comparison)
    Path("results/paired-repair.json").write_text(
        json.dumps(dict(replies=replies, checks=checks, attempts=comparison), indent=2)
    )


if __name__ == "__main__":
    main()
