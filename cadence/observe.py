"""Runtime counters in Prometheus text form, and saved benchmark results.

Counters hold event names and durations only: no audio, text or session ids.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import PlainTextResponse

RESULTS = Path("results")
# Events whose ``ms`` field is a stage duration worth summing.
STAGES = {"agent": "model", "audio": "synthesis", "endpoint": "endpoint_silence"}
COUNTED = (
    "user agent audio interrupt endpoint speculating accepted discarded "
    "tool receipt ignored error"
).split()

events: Counter = Counter()
stage_ms: Counter = Counter()
stage_n: Counter = Counter()
router = APIRouter()


def record(kind: str, args: dict) -> None:
    if kind not in COUNTED:
        return
    events[kind] += 1
    if kind in STAGES and isinstance(args.get("ms"), (int, float)):
        stage_ms[STAGES[kind]] += args["ms"]
        stage_n[STAGES[kind]] += 1


@router.get("/metrics", response_class=PlainTextResponse)
def metrics() -> str:
    lines = ["# TYPE cadence_events_total counter"]
    lines += [f'cadence_events_total{{type="{k}"}} {events[k]}' for k in COUNTED]
    lines.append("# TYPE cadence_stage_seconds summary")
    for stage in STAGES.values():
        label = f'{{stage="{stage}"}}'
        lines.append(f"cadence_stage_seconds_sum{label} {stage_ms[stage] / 1000}")
        lines.append(f"cadence_stage_seconds_count{label} {stage_n[stage]}")
    return "\n".join(lines) + "\n"


@router.get("/benchmarks")
def benchmarks() -> dict:
    """Committed result files the dashboard can display and export."""
    found = {}
    for name, path in (
        ("eot", RESULTS / "eot/summary.json"),
        ("runtime", RESULTS / "runtime.json"),
        ("tools", RESULTS / "invariants.json"),
    ):
        if path.is_file():
            found[name] = json.loads(path.read_text())
    return found
