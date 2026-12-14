"""Fault injection at the transaction boundary. Inputs are scripted control events, not ASR trials."""

import itertools
import json
from pathlib import Path

from cadence.booking import Booking

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
CASES = (
    "cut",
    "partial",
    "revise",
    "noise",
    "backchannel",
    "cancel",
    "timeout",
    "retry",
)


def execute(prompt, case):
    b = Booking(fault=case == "timeout")
    try:
        b.handle(prompt, risk=case == "noise")
        if case == "cut":
            b.interrupt()
        elif case == "partial":
            pass
        elif case == "revise":
            b.ack()
            b.handle(
                "Actually Delhi on Monday"
                if "Mumbai" in prompt
                else "Actually Mumbai on Friday"
            )
        elif case == "noise":
            b.ack()
        elif case == "backchannel":
            b.ack()
            b.handle("uh huh")
            return b.state()["count"] == 0
        elif case == "cancel":
            b.ack()
            b.handle("cancel")
        else:
            b.ack()
        b.handle("confirm")
        if case == "retry":
            b.ack()
            b.handle("confirm")
        s = b.state()
        if case in ("retry", "timeout"):
            return s["count"] == 1 and (case != "timeout" or s["recovered"])
        return s["count"] == 0
    finally:
        b.close()


def run():
    prompts = [
        f"Book {n} seats to {city} on {day}"
        for n, city, day in itertools.islice(
            itertools.product([2, 3, 15, 50], ["Delhi", "Mumbai"], DAYS), 50
        )
    ]
    rows = []
    for case in CASES:
        failures = [p for p in prompts if not execute(p, case)]
        rows.append(
            dict(
                case=case,
                total=len(prompts),
                failures=failures,
                passed=len(prompts) - len(failures),
            )
        )
    Path("results/transactions.json").write_text(json.dumps(rows, indent=2))
    print([(r["case"], r["passed"]) for r in rows])


if __name__ == "__main__":
    run()
