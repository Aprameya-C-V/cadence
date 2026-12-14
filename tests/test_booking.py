"""Tests for cadence.booking."""

from __future__ import annotations

import sqlite3

import pytest

from cadence.booking import Booking


@pytest.fixture
def booking():
    session = Booking()
    yield session
    session.close()


def _ready(session: Booking, text: str) -> Booking:
    """Collect details, play the readback, and acknowledge it."""
    session.handle(text)
    assert session.ack() is True
    return session


def _rows(db_path: str, session_id: str = "default") -> int:
    with sqlite3.connect(db_path) as conn:
        (count,) = conn.execute(
            "SELECT COUNT(*) FROM reservation WHERE session_id = ?", (session_id,)
        ).fetchone()
    return int(count)


class TestConstruction:
    def test_defaults_are_empty(self, booking):
        assert booking.state() == {
            "status": "collecting",
            "version": 0,
            "destination": None,
            "day": None,
            "passengers": None,
            "count": 0,
            "recovered": False,
            "disclosed": False,
            "destination_confidence": None,
            "echo_required": False,
        }

    def test_state_keys_are_exactly_the_contract(self, booking):
        assert set(booking.state()) == {
            "status",
            "version",
            "destination",
            "day",
            "passengers",
            "count",
            "recovered",
            "disclosed",
            "destination_confidence",
            "echo_required",
        }

    def test_rejects_blank_db_path(self):
        with pytest.raises(ValueError):
            Booking(db_path="  ")

    def test_rejects_blank_session_id(self):
        with pytest.raises(ValueError):
            Booking(session_id="")

    def test_rejects_non_string_text(self, booking):
        with pytest.raises(TypeError):
            booking.handle(15)  # type: ignore[arg-type]

    def test_rejects_empty_text(self, booking):
        with pytest.raises(ValueError):
            booking.handle("   ")

    def test_close_is_idempotent(self):
        session = Booking()
        session.close()
        session.close()


class TestParsing:
    @pytest.mark.parametrize(
        ("text", "passengers"),
        [
            ("Book fifteen seats to Delhi on Tuesday", 15),
            ("fifty seats to Delhi on Tuesday", 50),
            ("twenty five seats to Delhi on Tuesday", 25),
            ("twenty-five seats to Delhi on Tuesday", 25),
            ("12 seats to Delhi on Tuesday", 12),
            ("one seat to Delhi on tue", 1),
        ],
    )
    def test_passenger_counts(self, booking, text, passengers):
        booking.handle(text)
        assert booking.state()["passengers"] == passengers

    def test_fifteen_and_fifty_are_distinct(self, booking):
        booking.handle("fifteen seats to Delhi on Tuesday")
        assert booking.state()["passengers"] == 15
        booking.handle("actually fifty seats")
        assert booking.state()["passengers"] == 50

    @pytest.mark.parametrize(
        ("text", "destination"),
        [
            ("seats to Mumbai on Friday", "Mumbai"),
            ("seats to new delhi on Friday", "Delhi"),
            ("seats to bangalore on Friday", "Bengaluru"),
            ("seats to bombay on Friday", "Mumbai"),
            ("seats to cochin on Friday", "Kochi"),
        ],
    )
    def test_destinations_and_aliases(self, booking, text, destination):
        booking.handle(text)
        assert booking.state()["destination"] == destination

    @pytest.mark.parametrize(
        ("text", "day"),
        [
            ("to Delhi on Wednesday", "Wednesday"),
            ("to Delhi on thu", "Thursday"),
            ("to Delhi on Sunday", "Sunday"),
        ],
    )
    def test_days(self, booking, text, day):
        booking.handle(text)
        assert booking.state()["day"] == day

    def test_partial_fields_are_kept(self, booking):
        assert booking.handle("Mumbai") == "I still need the day and number of seats."
        assert booking.state()["destination"] == "Mumbai"
        assert booking.handle("Friday") == "I still need the number of seats."
        assert booking.state()["day"] == "Friday"
        assert booking.state()["passengers"] is None
        booking.handle("15 seats")
        assert booking.state()["passengers"] == 15
        assert booking.state()["status"] == "reviewing"

    def test_unknown_utterance_does_not_bump_version(self, booking):
        before = booking.state()["version"]
        reply = booking.handle("hello there")
        assert booking.state()["version"] == before
        assert "did not catch" in reply

    def test_out_of_range_count_is_refused(self, booking):
        assert booking.handle("100 seats to Delhi on Tuesday") == (
            "I can book between 1 and 99 seats."
        )
        assert booking.state()["passengers"] is None


class TestCommitGate:
    def test_readback_lists_every_critical_field(self, booking):
        reply = booking.handle("Book fifteen seats to Mumbai on Thursday")
        assert "15" in reply
        assert "Mumbai" in reply
        assert "Thursday" in reply

    def test_nothing_is_written_before_ack(self, booking):
        booking.handle("15 seats to Delhi on Tuesday")
        booking.handle("confirm")
        assert booking.state()["count"] == 0

    def test_ack_before_readback_is_refused(self, booking):
        booking.handle("15 seats to Delhi")
        assert booking.ack() is False
        assert booking.state()["disclosed"] is False

    def test_confirm_without_ack_repeats_readback(self, booking):
        booking.handle("15 seats to Delhi on Tuesday")
        reply = booking.handle("confirm")
        assert "Say confirm" in reply
        assert booking.state()["count"] == 0

    def test_full_path_writes_exactly_one_row(self, booking):
        _ready(booking, "Book fifteen seats to Delhi on Tuesday")
        reply = booking.handle("confirm")
        assert reply.startswith("Booked 15 seats to Delhi on Tuesday.")
        state = booking.state()
        assert state["status"] == "confirmed"
        assert state["count"] == 1
        assert state["disclosed"] is True

    def test_second_confirm_adds_nothing(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        booking.handle("confirm")
        reply = booking.handle("confirm")
        assert reply == "Already booked: 15 seats to Delhi on Tuesday."
        assert booking.state()["count"] == 1

    def test_count_matches_database(self, tmp_path):
        db_path = str(tmp_path / "booking.db")
        session = Booking(db_path=db_path, session_id="s1")
        _ready(session, "3 seats to Goa on Monday")
        session.handle("confirm")
        assert session.state()["count"] == _rows(db_path, "s1") == 1
        session.close()


class TestCorrections:
    def test_correction_replaces_and_invalidates_ack(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        assert booking.state()["status"] == "ready"
        reply = booking.handle("Actually Mumbai on Friday")
        state = booking.state()
        assert state["destination"] == "Mumbai"
        assert state["day"] == "Friday"
        assert state["passengers"] == 15
        assert state["disclosed"] is True  # the new readback was played
        assert state["status"] == "reviewing"
        assert "Mumbai" in reply
        booking.handle("confirm")
        assert booking.state()["count"] == 0

    def test_correction_bumps_version(self, booking):
        booking.handle("15 seats to Delhi on Tuesday")
        version = booking.state()["version"]
        booking.handle("actually 20 seats")
        assert booking.state()["version"] > version

    def test_repeat_requires_a_fresh_ack(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        assert booking.state()["status"] == "ready"
        reply = booking.handle("repeat")
        assert "Delhi" in reply
        assert booking.state()["status"] == "reviewing"
        booking.handle("confirm")
        assert booking.state()["count"] == 0


class TestInterruption:
    def test_confirm_after_interrupt_does_not_write(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        booking.interrupt()
        assert booking.state()["status"] == "reviewing"
        reply = booking.handle("confirm")
        assert "15 seats to Delhi on Tuesday" in reply
        assert booking.state()["count"] == 0

    def test_reacknowledging_after_interrupt_allows_commit(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        booking.interrupt()
        booking.handle("confirm")
        assert booking.ack() is True
        booking.handle("confirm")
        assert booking.state()["count"] == 1

    def test_interrupt_after_commit_changes_nothing(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        booking.handle("confirm")
        booking.interrupt()
        assert booking.state()["status"] == "confirmed"
        assert booking.state()["count"] == 1

    def test_interrupt_without_authorization_is_harmless(self, booking):
        booking.interrupt()
        assert booking.state()["status"] == "collecting"
        assert booking.state()["count"] == 0


class TestRisk:
    def test_risky_input_never_commits(self, booking):
        _ready(booking, "50 seats to Mumbai on Friday")
        reply = booking.handle("confirm", risk=True)
        assert "repeat the destination and the seat count" in reply
        assert booking.state()["count"] == 0

    def test_risky_input_does_not_apply_fields(self, booking):
        booking.handle("50 seats to Mumbai on Friday", risk=True)
        assert booking.state()["destination"] is None
        assert booking.state()["passengers"] is None

    def test_confirm_is_refused_until_restated(self, booking):
        booking.handle("50 seats to Mumbai on Friday", risk=True)
        assert "still need" in booking.handle("confirm")
        assert booking.state()["count"] == 0

    def test_partial_restatement_is_refused(self, booking):
        booking.handle("50 seats to Mumbai on Friday", risk=True)
        assert "still need" in booking.handle("Mumbai on Friday")
        assert booking.state()["destination"] is None

    def test_full_restatement_then_commit(self, booking):
        booking.handle("50 seats to Mumbai on Friday", risk=True)
        booking.handle("Mumbai fifty seats on Friday")
        assert booking.state()["passengers"] == 50
        booking.ack()
        booking.handle("confirm")
        assert booking.state()["count"] == 1


class TestCancellation:
    def test_cancel_writes_nothing(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        assert booking.handle("cancel") == "Cancelled. Nothing was booked."
        assert booking.state()["status"] == "cancelled"
        assert booking.state()["count"] == 0

    def test_confirm_after_cancel_writes_nothing(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        booking.handle("cancel")
        booking.handle("confirm")
        assert booking.state()["count"] == 0

    def test_new_booking_after_cancel_works(self, booking):
        _ready(booking, "15 seats to Delhi on Tuesday")
        booking.handle("cancel")
        booking.handle("2 seats to Pune on Sunday")
        booking.ack()
        booking.handle("confirm")
        state = booking.state()
        assert state["count"] == 1
        assert state["destination"] == "Pune"


class TestFaults:
    def test_timeout_after_commit_reconciles_by_key(self):
        session = Booking(fault=True)
        _ready(session, "3 seats to Goa on Monday")
        reply = session.handle("confirm")
        assert reply == (
            "The connection timed out, but 3 seats to Goa on Monday are booked."
        )
        state = session.state()
        assert state["status"] == "confirmed"
        assert state["recovered"] is True
        assert state["count"] == 1
        session.close()

    def test_reconfirm_after_fault_adds_no_row(self):
        session = Booking(fault=True)
        _ready(session, "3 seats to Goa on Monday")
        session.handle("confirm")
        session.handle("confirm")
        assert session.state()["count"] == 1
        session.close()


class TestReconnect:
    def test_reconnect_restores_and_deduplicates(self, tmp_path):
        db_path = str(tmp_path / "booking.db")
        first = Booking(db_path=db_path, session_id="s1", fault=True)
        _ready(first, "15 seats to Delhi on Tuesday")
        first.handle("confirm")
        first.close()

        second = Booking(db_path=db_path, session_id="s1")
        state = second.state()
        assert state["recovered"] is True
        assert state["status"] == "confirmed"
        assert state["count"] == 1
        assert state["passengers"] == 15
        assert (
            second.handle("confirm") == "Already booked: 15 seats to Delhi on Tuesday."
        )
        assert second.state()["count"] == 1
        second.close()
        assert _rows(db_path, "s1") == 1

    def test_sessions_are_isolated(self, tmp_path):
        db_path = str(tmp_path / "booking.db")
        one = Booking(db_path=db_path, session_id="alice")
        two = Booking(db_path=db_path, session_id="bob")
        _ready(one, "2 seats to Pune on Sunday")
        one.handle("confirm")
        assert one.state()["count"] == 1
        assert two.state()["count"] == 0
        assert two.state()["destination"] is None
        one.close()
        two.close()

    def test_draft_survives_reconnect_before_ack(self, tmp_path):
        db_path = str(tmp_path / "booking.db")
        first = Booking(db_path=db_path, session_id="s1")
        first.handle("15 seats to Delhi on Tuesday")
        first.close()

        second = Booking(db_path=db_path, session_id="s1")
        assert second.state()["destination"] == "Delhi"
        assert second.state()["status"] == "reviewing"
        assert second.ack() is True
        second.handle("confirm")
        assert second.state()["count"] == 1
        second.close()
