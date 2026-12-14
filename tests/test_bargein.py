import pytest

from cadence.bargein import should_ignore, should_interrupt
from cadence.runtime import phrases

REPLY = "Here is a longer answer so that there is time to interrupt."


@pytest.mark.parametrize("text", ["yeah", "o k", "right", "mm hmm", "i see", "unharmed", "yes but"])
def test_short_acknowledgements_do_not_stop_the_reply(text):
    assert not should_interrupt(text, 544, REPLY)
    assert should_ignore(text, 544, REPLY)


@pytest.mark.parametrize(
    "text,voiced",
    [("stop", 320), ("hold on", 672), ("actually i want one", 992)],
)
def test_real_interruptions_stop_the_reply(text, voiced):
    assert should_interrupt(text, voiced, REPLY)
    assert not should_ignore(text, voiced, REPLY)


def test_the_agents_own_words_are_treated_as_echo():
    for text in ("longer answer so that there", "no longer answer so that there is"):
        assert not should_interrupt(text, 2000, REPLY)
        assert should_ignore(text, 2000, REPLY)


def test_a_short_real_answer_is_committed_at_the_end():
    assert not should_ignore("no", 400, REPLY)
    assert not should_ignore("friday", 500, REPLY)


def test_unrecognised_long_speech_still_interrupts():
    assert should_interrupt("", 1600, REPLY)
    assert not should_interrupt("", 900, REPLY)


def test_phrases_split_an_opening_clause_and_lose_nothing():
    text = "If you book before Friday, the seats are held. Say confirm."
    assert phrases(text)[0] == "If you book before Friday, "
    assert "".join(phrases(text)) == text
    assert phrases("Sure, done.") == ["Sure, done."]


def test_count_homophones_apply_only_before_seats():
    from cadence.booking import parse_details

    assert parse_details("book too seats to pune on monday")["passengers"] == 2
    assert parse_details("book eighth seats to goa on friday")["passengers"] == 8
    assert "passengers" not in parse_details("that is too late for me")
