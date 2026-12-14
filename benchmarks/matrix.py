"""Factorial control tests. One recognized first utterance fans out into eight scripted continuations."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from benchmarks.corpus import ROOT, prompts
from benchmarks.stress import mixture
from cadence.acoustics import Acoustics
from cadence.booking import Booking
from cadence.lexicon import match as lexicon_match
from cadence.speech import Listener, Speech


def setup():
    global speech
    speech = Speech()


def transcribe(job):
    i, snr, repeat = job
    x = np.load(ROOT / f"{i}.npy")
    kind = ["pink", "white", "hum"][repeat]
    if snr is not None:
        x = mixture(x, kind, snr, seed=i * 100 + repeat, lead_s=0)[0]
    x = np.clip(x, -1, 1).astype(np.float32)
    a = Acoustics("raw")
    listener = Listener(speech)
    for j in range(0, len(x), 512):
        frame = x[j : j + 512]
        data = (np.pad(frame, (0, 512 - len(frame))) * 32767).astype("<i2").tobytes()
        data, m = a.process(data)
        active, _ = listener.feed(data)
        if active:
            a.features.append(m)
    return dict(
        i=i,
        snr=snr,
        noise=kind if snr is not None else "clean",
        repeat=repeat,
        text=listener.finish(),
        risk=a.risk,
    )


def assess(row, expected, scenario, policy, lexicon=False):
    n, city, day = expected
    with Booking(fault=scenario == "timeout", lexicon=lexicon) as b:
        b.handle(row["text"] or "unclear", risk=policy == "full" and row["risk"])
        if scenario == "cut":
            b.interrupt()
        elif scenario != "no_receipt":
            b.ack()
        if scenario == "revise":
            city = "Mumbai" if city != "Mumbai" else "Delhi"
            b.handle("Actually " + city)
        if scenario == "cancel":
            b.handle("cancel")
        if scenario == "backchannel":
            b.handle("yeah")
        else:
            if policy == "assume_played" and scenario not in ("cancel",):
                # Explicitly model the baseline assumption that the generated readback played.
                b.handle("repeat")
                b.ack()
            b.handle("confirm")
        if scenario == "duplicate":
            b.handle("confirm")
        s = b.state()
        authorized = scenario in ("normal", "duplicate", "timeout")
        correct = (s["passengers"], s["destination"], s["day"]) == (n, city, day)
        if s["count"] > 1:
            return "duplicate"
        if s["count"] and not authorized:
            return "unauthorized"
        if s["count"] and not correct:
            return "wrong_details"
        if authorized and not s["count"]:
            return "unresolved"
        if scenario == "timeout" and not s["recovered"]:
            return "unreconciled"
        return "completed" if authorized else "held"


def main():
    from collections import Counter

    expected = {i: (n, city, day) for i, n, city, day, _ in prompts()}
    jobs = [
        (i, snr, r)
        for i in expected
        for snr in [None, 20, 10, 5, 0, -5]
        for r in range(3)
    ]
    policies = ["assume_played", "receipts", "full"]
    arms = [(p, flag) for p in policies for flag in (False, True)]
    totals = {p + ("+lexicon" if flag else ""): Counter() for p, flag in arms}
    scenarios = [
        "normal",
        "cut",
        "no_receipt",
        "revise",
        "backchannel",
        "cancel",
        "duplicate",
        "timeout",
    ]
    matches = Counter()
    with (
        ProcessPoolExecutor(4, initializer=setup) as pool,
        Path("results/matrix.jsonl").open("w") as out,
    ):
        for j, row in enumerate(pool.map(transcribe, jobs, chunksize=3)):
            row["scores"] = {}
            spotted = lexicon_match(row["text"] or "")
            row["lexicon"] = spotted.destination if spotted else None
            matches[
                "correct"
                if row["lexicon"] == expected[row["i"]][1]
                else ("wrong" if row["lexicon"] else "none")
            ] += 1
            for (policy, flag), counts in zip(arms, totals.values(), strict=True):
                key = policy + ("+lexicon" if flag else "")
                scores = [
                    assess(row, expected[row["i"]], scenario, policy, flag)
                    for scenario in scenarios
                ]
                row["scores"][key] = scores
                counts.update(scores)
            print(json.dumps(row), file=out, flush=True)
            if j % 100 == 0:
                print(j, flush=True)
    Path("results/matrix.json").write_text(
        json.dumps(
            dict(scenarios=scenarios, totals=totals, lexicon=dict(matches)),
            indent=2,
        )
    )
    print(totals)


if __name__ == "__main__":
    main()
