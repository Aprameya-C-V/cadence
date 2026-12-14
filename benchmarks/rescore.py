"""Rescore the saved booking transcripts with the current parser. No audio is rerun.

Run:  uv run --no-sync python -m benchmarks.rescore
"""

import collections
import json
from pathlib import Path

from benchmarks.matrix import assess, prompts

SCENARIOS = ("normal", "cut", "no_receipt", "revise", "backchannel", "cancel", "duplicate", "timeout")


def main():
    expected = {i: (n, city, day) for i, n, city, day, _ in prompts()}
    rows = [json.loads(x) for x in Path("results/matrix.jsonl").read_text().splitlines()]
    totals, clean = collections.Counter(), collections.Counter()
    for row in rows:
        for scenario in SCENARIOS:
            score = assess(row, expected[row["i"]], scenario, "full", lexicon=True)
            totals[score] += 1
            if row["snr"] is None and scenario == "normal":
                clean[score] += 1
    result = {"runs": sum(totals.values()), "all": dict(totals), "clean_first_try": dict(clean)}
    Path("results/rescore.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
