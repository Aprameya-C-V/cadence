"""Closed-vocabulary destination matcher and its dialogue integration."""

import pytest

from cadence.booking import Booking
from cadence.lexicon import DESTINATIONS, match, phone_code, similarity


@pytest.mark.parametrize(
    ("utterance", "expected"),
    [
        ("book two seats to delly on monday", "Delhi"),
        ("book fifty seats to chinai on thursday", "Chennai"),
        ("book too seats to poona on saturday", "Pune"),
        ("the book eight seats to hyder about on friday", "Hyderabad"),
        ("book fifteen seats to goa on wednesday", "Goa"),
        ("book fifteen seats to go on wednesday", "Goa"),
        ("actually mumbai", "Mumbai"),
        ("mumbi", "Mumbai"),
        ("book two seats to pune on friday", "Pune"),
    ],
)
def test_recovers_city_variants(utterance, expected):
    spotted = match(utterance)
    assert spotted is not None
    assert spotted.destination == expected


@pytest.mark.parametrize(
    "utterance",
    [
        "book three seats to one buy on tuesday",
        "book three seats to mind buy on tuesday",
        "yeah",
        "go ahead",
        "what too seeks to mind for him",
        "book two seats to 806 on monday",
        "",
    ],
)
def test_returns_none_instead_of_guessing(utterance):
    assert match(utterance) is None


def test_does_not_take_a_weekday_or_count_as_a_city():
    assert match("book two seats to monday on friday") is None
    assert match("fifteen") is None


def test_phone_code_folds_spelling_variants():
    assert phone_code("delly") == phone_code("delhi")
    assert phone_code("poona") == phone_code("pune")
    assert phone_code("chinai") == phone_code("chennai")
    assert similarity("", "abc") == 0.0
    assert similarity("kAn", "kAn") == 1.0


def test_parse_details_is_public_and_matches_the_booking_parser():
    from cadence.booking import parse_details

    assert parse_details("book two seats to delhi on monday") == {
        "destination": "Delhi",
        "day": "Monday",
        "passengers": 2,
    }
    assert parse_details("book two seats to delly on monday") == {
        "day": "Monday",
        "passengers": 2,
    }
    assert parse_details("book two seats to delly on monday", lexicon=True) == {
        "destination": "Delhi",
        "day": "Monday",
        "passengers": 2,
        "destination_confidence": 1.0,
    }


def test_destination_pool_is_the_booking_pool():
    from cadence.booking import DESTINATIONS as BOOKING

    assert DESTINATIONS == BOOKING


def test_booking_with_lexicon_commits_a_misheard_city():
    with Booking(lexicon=True) as session:
        session.handle("book two seats to delly on monday")
        assert session.state()["destination"] == "Delhi"
        session.ack()
        reply = session.handle("confirm")
        assert "Booked 2 seats to Delhi on Monday" in reply
        assert session.state()["count"] == 1


def test_booking_without_lexicon_still_asks_for_the_city():
    with Booking() as session:
        reply = session.handle("book two seats to delly on monday")
        assert "Which city" in reply
        assert session.state()["destination"] is None


def test_exact_alias_still_wins_over_the_matcher():
    with Booking(lexicon=True) as session:
        session.handle("book two seats to bombay on monday")
        assert session.state()["destination"] == "Mumbai"


def test_lexicon_does_not_bypass_the_receipt_gate():
    with Booking(lexicon=True) as session:
        session.handle("book two seats to delly on monday")
        session.handle("confirm")
        assert session.state()["count"] == 0
        session.interrupt()
        session.ack()
        assert session.state()["count"] == 0


def test_echo_gate_demands_the_city_before_commit():
    with Booking(lexicon=True, echo=True) as session:
        reply = session.handle("book two seats to delly on monday")
        assert "Say confirm, the city name and the seat count" in reply
        session.ack()
        assert session.state()["echo_required"] is True

        reply = session.handle("confirm")
        assert "Say confirm, the city name and the seat count" in reply
        assert session.state()["count"] == 0

        reply = session.handle("confirm Delhi")
        assert "seat count" in reply
        assert session.state()["count"] == 0

        reply = session.handle("confirm Delhi two")
        assert "Booked 2 seats to Delhi on Monday" in reply
        assert session.state()["count"] == 1


def test_echo_gate_treats_a_different_city_as_a_correction():
    with Booking(lexicon=True, echo=True) as session:
        session.handle("book two seats to delly on monday")
        session.ack()
        reply = session.handle("confirm Mumbai two")
        assert "seats to Mumbai" in reply
        assert session.state()["destination"] == "Mumbai"
        assert session.state()["count"] == 0

        session.ack()
        reply = session.handle("confirm Mumbai two")
        assert "Booked 2 seats to Mumbai on Monday" in reply
        assert session.state()["count"] == 1


def test_exact_alias_needs_no_echo():
    with Booking(lexicon=True, echo=True) as session:
        session.handle("book two seats to delhi on monday")
        session.ack()
        assert session.state()["echo_required"] is False
        assert "Booked" in session.handle("confirm")
        assert session.state()["count"] == 1


def test_echo_gate_corrects_a_count_instead_of_committing_it():
    with Booking(lexicon=True, echo=True) as session:
        session.handle("book two seats to delly on monday")
        session.ack()
        reply = session.handle("confirm Delhi fifteen")
        assert session.state()["passengers"] == 15
        assert session.state()["count"] == 0
        assert "seats to Delhi" in reply


def test_a_restatement_before_the_receipt_does_not_authorize(tmp_path):
    with Booking(lexicon=True, echo=True) as session:
        session.handle("book two seats to delly on monday")
        reply = session.handle("confirm Delhi two")
        assert session.state()["count"] == 0
        assert "seats to Delhi" in reply

        assert session.ack() is True
        reply = session.handle("confirm")
        assert "seat count" in reply
        assert session.state()["count"] == 0

        assert "Booked" in session.handle("confirm Delhi two")
        assert session.state()["count"] == 1


def test_reconnect_keeps_the_restatement_requirement(tmp_path):
    db_path = str(tmp_path / "echo.db")
    first = Booking(db_path=db_path, session_id="s1", lexicon=True, echo=True)
    first.handle("book two seats to delly on monday")
    first.ack()
    first.close()

    second = Booking(db_path=db_path, session_id="s1", lexicon=True, echo=True)
    assert second.state()["destination"] == "Delhi"
    assert second.state()["echo_required"] is True
    assert second.state()["count"] == 0
    assert "seat count" in second.handle("confirm")
    assert second.state()["count"] == 0
    second.ack()
    assert "Booked" in second.handle("confirm Delhi two")
    assert second.state()["count"] == 1
    second.close()


def test_contradictory_weekday_in_the_confirmation_is_a_correction():
    with Booking(lexicon=True, echo=True) as session:
        session.handle("book two seats to delly on tuesday")
        session.ack()
        reply = session.handle("confirm Delhi two Friday")
        assert session.state()["day"] == "Friday"
        assert session.state()["count"] == 0
        assert "Friday" in reply


def test_retraction_inside_the_confirmation_blocks_the_commit():
    with Booking(lexicon=True, echo=True) as session:
        session.handle("book two seats to delly on monday")
        session.ack()
        reply = session.handle("confirm Delhi two no wait")
        assert session.state()["count"] == 0
        assert "seats to Delhi" in reply
        assert session.state()["echo_required"] is True
