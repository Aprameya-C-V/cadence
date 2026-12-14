"""Tests for cadence.analysis."""

from __future__ import annotations

import json
import pathlib

import pytest

from cadence.analysis import analyze, rank

RESULTS = pathlib.Path(__file__).resolve().parents[1] / "results"
QUIET = RESULTS / "replay-quiet.jsonl"
M4 = RESULTS / "m4-replay.jsonl"


def write_jsonl(path: pathlib.Path, trials: list[object]) -> pathlib.Path:
    path.write_text(
        "\n".join(
            json.dumps(trial) if not isinstance(trial, str) else trial
            for trial in trials
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def trial(
    strategy="fixed",
    speculate=False,
    user_at=1000,
    audio_at=2000,
    audio_ms=900,
    agent_ms=80,
    extra_events=(),
) -> dict:
    return {
        "strategy": strategy,
        "speculate": speculate,
        "events": [
            {"type": "user", "at": user_at, "turn": 1, "text": "hello"},
            *extra_events,
            {
                "type": "agent",
                "at": user_at + 50,
                "text": "hi",
                "turn": 1,
                "ms": agent_ms,
            },
            {
                "type": "audio",
                "at": audio_at,
                "turn": 1,
                "seq": 0,
                "rate": 24000,
                "ms": audio_ms,
            },
        ],
    }


class TestAnalyzeRealTraces:
    def test_quiet_pass_rows(self):
        rows = analyze(QUIET)
        assert len(rows) == 6
        assert [row["strategy"] for row in rows] == [
            "fixed",
            "fixed",
            "vad",
            "vad",
            "adaptive",
            "adaptive",
        ]
        assert [row["total_ms"] for row in rows] == [
            1256,
            1158,
            1084,
            1107,
            1081,
            1056,
        ]
        assert [row["synth_ms"] for row in rows] == [1159, 1085, 1001, 1007, 995, 997]
        assert [row["model_ms"] for row in rows] == [97, 73, 83, 100, 86, 59]
        assert [row["accepted"] for row in rows] == [0, 1, 0, 0, 0, 1]
        assert [row["discarded"] for row in rows] == [0, 1, 0, 1, 0, 1]
        assert [row["speculate"] for row in rows] == [
            False,
            True,
            False,
            True,
            False,
            True,
        ]
        for row in rows:
            assert set(row) == {
                "strategy",
                "speculate",
                "total_ms",
                "synth_ms",
                "model_ms",
                "accepted",
                "discarded",
            }

    def test_m4_pass_includes_slow_adaptive_trial(self):
        rows = analyze(M4)
        assert len(rows) == 6
        assert [(row["strategy"], row["speculate"]) for row in rows] == [
            ("fixed", False),
            ("fixed", True),
            ("vad", False),
            ("vad", True),
            ("adaptive", False),
            ("adaptive", True),
        ]
        assert [row["total_ms"] for row in rows] == [1205, 1045, 1355, 1082, 1087, 5776]
        assert rows[-1]["synth_ms"] == 2575
        assert rows[-1]["model_ms"] == 3199
        assert rows[-1]["accepted"] == 1 and rows[-1]["discarded"] == 1

    def test_barge_trace_is_not_a_trial(self):
        with pytest.raises(ValueError, match="strategy"):
            analyze(RESULTS / "barge.jsonl")


class TestAnalyzeValidation:
    def test_missing_file(self, tmp_path):
        with pytest.raises(ValueError, match="does not exist"):
            analyze(tmp_path / "absent.jsonl")

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.jsonl"
        path.write_text("\n\n", encoding="utf-8")
        with pytest.raises(ValueError, match="no trials"):
            analyze(path)

    def test_invalid_json_reports_line(self, tmp_path):
        path = write_jsonl(tmp_path / "bad.jsonl", [trial(), "{not json"])
        with pytest.raises(ValueError, match=r"bad\.jsonl:2: invalid JSON"):
            analyze(path)

    def test_non_object_trial(self, tmp_path):
        path = write_jsonl(tmp_path / "list.jsonl", [[1, 2, 3]])
        with pytest.raises(ValueError, match="JSON object"):
            analyze(path)

    def test_missing_strategy(self, tmp_path):
        broken = trial()
        del broken["strategy"]
        path = write_jsonl(tmp_path / "no-strategy.jsonl", [broken])
        with pytest.raises(ValueError, match="non-empty string 'strategy'"):
            analyze(path)

    def test_non_boolean_speculate(self, tmp_path):
        broken = trial()
        broken["speculate"] = 1
        path = write_jsonl(tmp_path / "speculate.jsonl", [broken])
        with pytest.raises(ValueError, match="'speculate' must be a boolean"):
            analyze(path)

    def test_missing_events(self, tmp_path):
        broken = trial()
        broken["events"] = []
        path = write_jsonl(tmp_path / "no-events.jsonl", [broken])
        with pytest.raises(ValueError, match="non-empty 'events'"):
            analyze(path)

    def test_non_object_event(self, tmp_path):
        broken = trial()
        broken["events"].append("oops")
        path = write_jsonl(tmp_path / "event.jsonl", [broken])
        with pytest.raises(ValueError, match="event must be a JSON object"):
            analyze(path)

    def test_missing_user_event(self, tmp_path):
        broken = trial()
        broken["events"] = [
            event for event in broken["events"] if event["type"] != "user"
        ]
        path = write_jsonl(tmp_path / "no-user.jsonl", [broken])
        with pytest.raises(ValueError, match="no 'user' event"):
            analyze(path)

    def test_missing_audio_event(self, tmp_path):
        broken = trial()
        broken["events"] = [
            event for event in broken["events"] if event["type"] != "audio"
        ]
        path = write_jsonl(tmp_path / "no-audio.jsonl", [broken])
        with pytest.raises(ValueError, match="no 'audio' event"):
            analyze(path)

    def test_missing_agent_event(self, tmp_path):
        broken = trial()
        broken["events"] = [
            event for event in broken["events"] if event["type"] != "agent"
        ]
        path = write_jsonl(tmp_path / "no-agent.jsonl", [broken])
        with pytest.raises(ValueError, match="no 'agent' event"):
            analyze(path)

    def test_audio_without_ms(self, tmp_path):
        broken = trial()
        del broken["events"][-1]["ms"]
        path = write_jsonl(tmp_path / "audio-ms.jsonl", [broken])
        with pytest.raises(ValueError, match="'ms' must be an integer"):
            analyze(path)

    def test_audio_before_user(self, tmp_path):
        path = write_jsonl(
            tmp_path / "order.jsonl", [trial(user_at=2000, audio_at=1500)]
        )
        with pytest.raises(ValueError, match="audio event precedes the user event"):
            analyze(path)

    def test_counts_accepted_and_discarded(self, tmp_path):
        extra = [
            {"type": "discarded", "at": 1100},
            {"type": "discarded", "at": 1200},
            {"type": "accepted", "at": 1300},
        ]
        path = write_jsonl(tmp_path / "counts.jsonl", [trial(extra_events=extra)])
        rows = analyze(path)
        assert rows[0]["accepted"] == 1
        assert rows[0]["discarded"] == 2

    def test_blank_lines_are_skipped(self, tmp_path):
        path = write_jsonl(
            tmp_path / "blanks.jsonl", [trial(), "", trial(strategy="vad")]
        )
        assert [row["strategy"] for row in analyze(path)] == ["fixed", "vad"]


class TestRank:
    def test_real_trace_budget(self):
        rows = rank(analyze(QUIET), budget_ms=1100)
        assert [
            (row["strategy"], row["speculate"], row["total_ms"]) for row in rows
        ] == [
            ("adaptive", True, 1056),
            ("adaptive", False, 1081),
            ("vad", False, 1084),
        ]
        assert all(row["total_ms"] <= 1100 for row in rows)

    def test_budget_is_inclusive(self):
        rows = rank(analyze(QUIET), budget_ms=1056)
        assert [row["total_ms"] for row in rows] == [1056]

    def test_allow_speculation_false_drops_speculative_rows(self):
        rows = rank(analyze(QUIET), budget_ms=5000, allow_speculation=False)
        assert [row["speculate"] for row in rows] == [False, False, False]
        assert [row["strategy"] for row in rows] == ["adaptive", "vad", "fixed"]

    def test_ties_prefer_no_speculation(self):
        rows = [
            {"strategy": "fixed", "speculate": True, "total_ms": 900},
            {"strategy": "vad", "speculate": False, "total_ms": 900},
        ]
        assert [row["speculate"] for row in rank(rows, budget_ms=1000)] == [False, True]

    def test_ties_prefer_alphabetical_strategy(self):
        rows = [
            {"strategy": "vad", "speculate": False, "total_ms": 900},
            {"strategy": "adaptive", "speculate": False, "total_ms": 900},
            {"strategy": "fixed", "speculate": False, "total_ms": 900},
        ]
        assert [row["strategy"] for row in rank(rows, budget_ms=1000)] == [
            "adaptive",
            "fixed",
            "vad",
        ]

    def test_inputs_are_not_mutated(self):
        rows = analyze(QUIET)
        order = list(rows)
        ranked = rank(rows, budget_ms=1200)
        assert rows == order
        ranked[0]["strategy"] = "changed"
        assert rows[0]["strategy"] == "fixed"

    def test_empty_result_when_budget_too_small(self):
        assert rank(analyze(QUIET), budget_ms=10) == []

    def test_invalid_budget(self):
        with pytest.raises(ValueError, match="budget_ms must be an integer"):
            rank([], budget_ms="1000")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must not be negative"):
            rank([], budget_ms=-1)

    def test_invalid_row_is_rejected(self):
        with pytest.raises(ValueError, match="'total_ms' must be an integer"):
            rank([{"strategy": "fixed", "speculate": False}], budget_ms=1000)
        with pytest.raises(ValueError, match="row must be a dict"):
            rank(["nope"], budget_ms=1000)  # type: ignore[list-item]
