"""Parse Cadence replay traces and rank configurations by latency."""

from __future__ import annotations

import json
import pathlib

EVENT_TYPES = ("user", "agent", "audio")


def _integer(event: dict, key: str, where: str) -> int:
    value = event.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{where}: event field {key!r} must be an integer, got {value!r}"
        )
    if value < 0:
        raise ValueError(
            f"{where}: event field {key!r} must not be negative, got {value}"
        )
    return value


def _first(events: list[dict], kind: str, where: str) -> dict:
    for event in events:
        if event.get("type") == kind:
            return event
    raise ValueError(f"{where}: trial has no {kind!r} event")


def _parse_trial(trial: object, where: str) -> dict:
    if not isinstance(trial, dict):
        raise ValueError(f"{where}: trial must be a JSON object")

    strategy = trial.get("strategy")
    if not isinstance(strategy, str) or not strategy.strip():
        raise ValueError(f"{where}: trial needs a non-empty string 'strategy'")

    speculate = trial.get("speculate")
    if not isinstance(speculate, bool):
        raise ValueError(
            f"{where}: trial field 'speculate' must be a boolean, got {speculate!r}"
        )

    events = trial.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError(f"{where}: trial needs a non-empty 'events' list")
    for event in events:
        if not isinstance(event, dict):
            raise ValueError(f"{where}: every event must be a JSON object")

    user_at = _integer(_first(events, "user", where), "at", where)
    audio = _first(events, "audio", where)
    audio_at = _integer(audio, "at", where)
    synth_ms = _integer(audio, "ms", where)
    model_ms = _integer(_first(events, "agent", where), "ms", where)

    total_ms = audio_at - user_at
    if total_ms < 0:
        raise ValueError(
            f"{where}: audio event precedes the user event ({audio_at} < {user_at})"
        )

    return {
        "strategy": strategy.strip(),
        "speculate": speculate,
        "total_ms": total_ms,
        "synth_ms": synth_ms,
        "model_ms": model_ms,
        "accepted": sum(1 for event in events if event.get("type") == "accepted"),
        "discarded": sum(1 for event in events if event.get("type") == "discarded"),
    }


def analyze(path: pathlib.Path) -> list[dict]:
    """Read a JSONL trace file and return one summary row per trial."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise ValueError(f"{path}: trace file does not exist or is not a regular file")

    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            where = f"{path}:{number}"
            try:
                trial = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: invalid JSON ({exc.msg})") from exc
            rows.append(_parse_trial(trial, where))

    if not rows:
        raise ValueError(f"{path}: no trials found")
    return rows


def rank(
    rows: list[dict],
    budget_ms: int,
    allow_speculation: bool = True,
) -> list[dict]:
    """Return feasible rows fastest first within an inclusive budget."""
    if isinstance(budget_ms, bool) or not isinstance(budget_ms, int):
        raise ValueError(f"budget_ms must be an integer, got {budget_ms!r}")
    if budget_ms < 0:
        raise ValueError(f"budget_ms must not be negative, got {budget_ms}")

    feasible: list[dict] = []
    for index, row in enumerate(rows):
        where = f"row {index}"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: row must be a dict")

        total_ms = row.get("total_ms")
        if isinstance(total_ms, bool) or not isinstance(total_ms, int):
            raise ValueError(
                f"{where}: field 'total_ms' must be an integer, got {total_ms!r}"
            )
        if total_ms < 0:
            raise ValueError(
                f"{where}: field 'total_ms' must not be negative, got {total_ms}"
            )

        speculate = row.get("speculate")
        if not isinstance(speculate, bool):
            raise ValueError(
                f"{where}: field 'speculate' must be a boolean, got {speculate!r}"
            )

        strategy = row.get("strategy")
        if not isinstance(strategy, str) or not strategy:
            raise ValueError(f"{where}: field 'strategy' must be a non-empty string")

        if total_ms > budget_ms:
            continue
        if speculate and not allow_speculation:
            continue
        feasible.append(dict(row))

    feasible.sort(key=lambda row: (row["total_ms"], row["speculate"], row["strategy"]))
    return feasible
