"""Recognition-aware front-end cascade selection."""

from cadence.runtime import choose_transcript


def test_prefers_the_front_end_that_fills_more_slots():
    raw = "book two seats to something unclear on monday"
    alternative = "book two seats to delly on monday"
    text, chosen, detail = choose_transcript(raw, -0.2, alternative, -0.4)
    assert chosen == "wiener"
    assert text == alternative
    assert detail["alternative_slots"] > detail["raw_slots"]


def test_ties_stay_with_unprocessed_audio():
    text, chosen, detail = choose_transcript(
        "book two seats to delhi on monday", -0.3, "book two seats to delhi on monday", -0.3
    )
    assert chosen == "raw"
    assert text.startswith("book two seats to delhi")
    assert "tie" in detail["reason"]


def test_higher_confidence_wins_when_slots_are_equal():
    _, chosen, _ = choose_transcript(
        "book two seats to chinai on monday", -0.9, "book two seats to chennai on monday", -0.2
    )
    assert chosen == "wiener"


def test_silent_alternative_keeps_the_primary_transcript():
    text, chosen, detail = choose_transcript("book two seats to delhi", -0.3, "", -10.0)
    assert chosen == "raw"
    assert text == "book two seats to delhi"
    assert detail["reason"] == "alternative empty"
