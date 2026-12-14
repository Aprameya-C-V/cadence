"""Tests for cadence.turns."""

from __future__ import annotations

import math

import pytest

from cadence.turns import (
    BASE_DELAY_MS,
    FIXED_DELAY_MS,
    MAX_DELAY_MS,
    MIN_DELAY_MS,
    PAUSE_WINDOW,
    VAD_BASE_MS,
    VAD_PAUSE_SCALE,
    Endpoint,
    Playback,
)


class TestEndpointConstruction:
    def test_known_strategies_are_accepted(self):
        for name in ("fixed", "vad", "adaptive"):
            assert Endpoint(name).strategy == name

    def test_strategy_is_normalized(self):
        assert Endpoint("  Adaptive ").strategy == "adaptive"

    def test_unknown_strategy_is_rejected(self):
        with pytest.raises(ValueError):
            Endpoint("magic")

    def test_blank_strategy_is_rejected(self):
        with pytest.raises(ValueError):
            Endpoint("")

    def test_non_string_strategy_is_rejected(self):
        with pytest.raises(TypeError):
            Endpoint(1)  # type: ignore[arg-type]

    def test_fresh_detector_has_no_pauses(self):
        assert Endpoint("adaptive").pauses == ()


class TestEndpointFixed:
    def test_fixed_ignores_text(self):
        ep = Endpoint("fixed")
        assert ep.delay_ms("") == FIXED_DELAY_MS
        assert ep.delay_ms("and") == FIXED_DELAY_MS
        assert ep.delay_ms("Done.") == FIXED_DELAY_MS
        assert ep.delay_ms("Can you check?") == FIXED_DELAY_MS

    def test_fixed_ignores_observed_timing(self):
        ep = Endpoint("fixed")
        before = ep.delay_ms("hello")
        for pause in (50, 200, 900, 1500):
            ep.observe_pause(pause)
        assert ep.delay_ms("hello") == before == FIXED_DELAY_MS

    def test_fixed_still_records_pauses(self):
        ep = Endpoint("fixed")
        ep.observe_pause(320)
        assert ep.pauses == (320,)


class TestEndpointVad:
    def test_default_baseline_before_observations(self):
        assert Endpoint("vad").delay_ms("anything") == round(
            VAD_BASE_MS * VAD_PAUSE_SCALE
        )

    def test_vad_ignores_semantics(self):
        ep = Endpoint("vad")
        assert ep.delay_ms("") == ep.delay_ms("and")
        assert ep.delay_ms("Done.") == ep.delay_ms("Can you check?")
        assert ep.delay_ms("First,") == ep.delay_ms("I think")

    def test_vad_waits_longer_for_a_slow_speaker(self):
        ep = Endpoint("vad")
        baseline = ep.delay_ms("hello")
        ep.observe_pause(800)
        assert ep.delay_ms("hello") > baseline

    def test_vad_shortens_for_quick_resumptions(self):
        ep = Endpoint("vad")
        baseline = ep.delay_ms("hello")
        for pause in (120, 150, 130):
            ep.observe_pause(pause)
        assert ep.delay_ms("hello") < baseline

    def test_vad_clamps_absurd_measurements(self):
        ep = Endpoint("vad")
        ep.observe_pause(10_000_000)
        assert ep.delay_ms("hello") == MAX_DELAY_MS

        ep.reset()
        ep.observe_pause(0)
        assert ep.delay_ms("hello") == MIN_DELAY_MS


class TestEndpointAdaptive:
    def test_sentence_final_text_is_committed_sooner(self):
        ep = Endpoint("adaptive")
        assert ep.delay_ms("Book the room.") < ep.delay_ms("Book the room")
        assert ep.delay_ms("Book the room!") < ep.delay_ms("Book")
        assert ep.delay_ms("Book the room?") < ep.delay_ms("Book the room")
        assert ep.delay_ms("Book the room.") == round(BASE_DELAY_MS * 0.6)

    def test_dangling_clause_waits_longer(self):
        ep = Endpoint("adaptive")
        assert ep.delay_ms("I need to") > ep.delay_ms("I need")
        assert ep.delay_ms("First,") > ep.delay_ms("First")
        assert ep.delay_ms("First,") == round(BASE_DELAY_MS * 1.5)

    def test_filler_and_conjunctions_wait_longer(self):
        ep = Endpoint("adaptive")
        plain = ep.delay_ms("hello")
        assert ep.delay_ms("and") > plain
        assert ep.delay_ms("um") > plain
        assert ep.delay_ms("because") > plain

    def test_plain_words_use_the_base_delay(self):
        ep = Endpoint("adaptive")
        assert ep.delay_ms("hello") == BASE_DELAY_MS
        assert ep.delay_ms("") == BASE_DELAY_MS
        assert ep.delay_ms("   ") == BASE_DELAY_MS

    def test_closing_quotes_do_not_hide_punctuation(self):
        ep = Endpoint("adaptive")
        assert ep.delay_ms('He said "wait."') < ep.delay_ms("He said wait")
        assert ep.delay_ms('"and"') > ep.delay_ms("hello")

    def test_timing_adapts_within_the_session(self):
        ep = Endpoint("adaptive")
        before = ep.delay_ms("hello there")
        for _ in range(5):
            ep.observe_pause(900)
        after = ep.delay_ms("hello there")
        assert after > before

    def test_semantics_and_timing_combine(self):
        ep = Endpoint("adaptive")
        quick = Endpoint("adaptive")
        for _ in range(5):
            quick.observe_pause(120)
        # A finished sentence stays shorter than a dangling clause in both.
        assert ep.delay_ms("Done.") < ep.delay_ms("and")
        assert quick.delay_ms("Done.") < quick.delay_ms("and")
        # Being slow on the session pushes both of them out.
        assert quick.delay_ms("and") < ep.delay_ms("and")

    @pytest.mark.parametrize(
        "text",
        ["", " ", "Done.", "and", "Can you check?", "First,", 'she said "ok"'],
    )
    def test_delay_always_within_bounds(self, text):
        for pauses in ([], [0], [12, 0, 3], [50_000], [200, 200, 200]):
            ep = Endpoint("adaptive")
            for pause in pauses:
                ep.observe_pause(pause)
            delay = ep.delay_ms(text)
            assert isinstance(delay, int)
            assert MIN_DELAY_MS <= delay <= MAX_DELAY_MS

    def test_delay_is_deterministic(self):
        ep = Endpoint("adaptive")
        ep.observe_pause(280)
        ep.observe_pause(410)
        assert ep.delay_ms("so then") == ep.delay_ms("so then")

    def test_non_string_text_is_rejected(self):
        with pytest.raises(TypeError):
            Endpoint("adaptive").delay_ms(None)  # type: ignore[arg-type]


class TestEndpointObservations:
    @pytest.mark.parametrize(
        "value",
        [-1, -0.5, math.nan, math.inf, -math.inf, "300", None, True, False, [300]],
    )
    def test_invalid_measurements_are_ignored(self, value):
        ep = Endpoint("vad")
        ep.observe_pause(250)
        before = ep.pauses
        ep.observe_pause(value)  # type: ignore[arg-type]
        assert ep.pauses == before
        assert ep.delay_ms("hello") == round(250 * VAD_PAUSE_SCALE)

    def test_float_measurements_are_rounded(self):
        ep = Endpoint("vad")
        ep.observe_pause(319.6)
        assert ep.pauses == (320,)

    def test_history_is_bounded(self):
        ep = Endpoint("adaptive")
        for pause in range(100):
            ep.observe_pause(pause)
        assert len(ep.pauses) <= PAUSE_WINDOW
        assert ep.pauses[-1] == 99

    def test_oldest_pauses_fall_out_of_the_window(self):
        ep = Endpoint("vad")
        for _ in range(PAUSE_WINDOW):
            ep.observe_pause(10)
        ep.observe_pause(900)
        assert 10 in ep.pauses
        assert len(ep.pauses) == PAUSE_WINDOW
        assert ep.delay_ms("hello") == MIN_DELAY_MS

    def test_reset_starts_a_new_session(self):
        ep = Endpoint("adaptive")
        for _ in range(5):
            ep.observe_pause(900)
        ep.reset()
        assert ep.pauses == ()
        assert ep.delay_ms("hello") == BASE_DELAY_MS


class TestPlaybackSending:
    def test_fragments_concatenate_exactly(self):
        pb = Playback()
        for seq, text in enumerate(["  Hello", ", ", "world", "!  "]):
            pb.sent(0, seq, text)
        pb.ack(0, 3)
        assert pb.heard(0) == "  Hello, world!  "

    def test_fragments_are_not_visible_until_acked(self):
        pb = Playback()
        pb.sent(0, 0, "Hello")
        pb.sent(0, 1, " there")
        assert pb.heard(0) == ""
        pb.ack(0, 0)
        assert pb.heard(0) == "Hello"

    def test_empty_fragments_are_preserved(self):
        pb = Playback()
        pb.sent(0, 0, "a")
        pb.sent(0, 1, "")
        pb.sent(0, 2, "b")
        pb.ack(0, 2)
        assert pb.heard(0) == "ab"

    def test_first_chunk_must_be_seq_zero(self):
        pb = Playback()
        with pytest.raises(ValueError):
            pb.sent(0, 1, "late")

    def test_gaps_are_rejected(self):
        pb = Playback()
        pb.sent(0, 0, "a")
        with pytest.raises(ValueError):
            pb.sent(0, 2, "c")
        # The failed send left the turn intact.
        pb.sent(0, 1, "b")
        pb.sent(0, 2, "c")
        pb.ack(0, 2)
        assert pb.heard(0) == "abc"

    def test_identical_retry_is_idempotent(self):
        pb = Playback()
        pb.sent(0, 0, "a")
        pb.sent(0, 0, "a")
        pb.sent(0, 1, "b")
        pb.ack(0, 1)
        assert pb.heard(0) == "ab"

    def test_conflicting_retry_is_rejected(self):
        pb = Playback()
        pb.sent(0, 0, "a")
        with pytest.raises(ValueError):
            pb.sent(0, 0, "z")
        pb.ack(0, 0)
        assert pb.heard(0) == "a"

    def test_turns_are_independent(self):
        pb = Playback()
        pb.sent(0, 0, "zero")
        pb.sent(1, 0, "one")
        pb.ack(1, 0)
        assert pb.heard(0) == ""
        assert pb.heard(1) == "one"

    @pytest.mark.parametrize("bad_turn", [-1, "0", None, 1.5, True])
    def test_invalid_turn_is_rejected_on_send(self, bad_turn):
        with pytest.raises((TypeError, ValueError)):
            Playback().sent(bad_turn, 0, "x")  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_seq", [-1, "0", None, 1.5, True])
    def test_invalid_seq_is_rejected_on_send(self, bad_seq):
        with pytest.raises((TypeError, ValueError)):
            Playback().sent(0, bad_seq, "x")  # type: ignore[arg-type]

    def test_non_string_fragment_is_rejected(self):
        with pytest.raises(TypeError):
            Playback().sent(0, 0, b"x")  # type: ignore[arg-type]


class TestPlaybackAcknowledgement:
    def test_ack_is_cumulative(self):
        pb = Playback()
        for seq, text in enumerate(["a", "b", "c"]):
            pb.sent(0, seq, text)
        pb.ack(0, 1)
        assert pb.heard(0) == "ab"
        pb.ack(0, 2)
        assert pb.heard(0) == "abc"

    def test_stale_ack_is_ignored(self):
        pb = Playback()
        for seq, text in enumerate(["a", "b", "c"]):
            pb.sent(0, seq, text)
        pb.ack(0, 2)
        pb.ack(0, 1)
        pb.ack(0, 0)
        assert pb.heard(0) == "abc"

    def test_ack_for_unsent_chunk_is_ignored(self):
        pb = Playback()
        pb.sent(0, 0, "a")
        pb.ack(0, 5)
        pb.ack(0, 1)
        assert pb.heard(0) == ""
        pb.ack(0, 0)
        assert pb.heard(0) == "a"

    def test_ack_for_unknown_turn_is_ignored(self):
        pb = Playback()
        pb.ack(3, 0)
        assert pb.heard(3) == ""
        assert pb.tracked_turns == ()
        # The ignored ack did not reserve the turn.
        pb.sent(3, 0, "later")
        pb.ack(3, 0)
        assert pb.heard(3) == "later"

    @pytest.mark.parametrize("bad_turn", [-1, "0", None, 1.5, True])
    def test_invalid_ack_turn_is_ignored(self, bad_turn):
        pb = Playback()
        pb.sent(0, 0, "a")
        pb.ack(bad_turn, 0)  # type: ignore[arg-type]
        assert pb.heard(0) == ""

    @pytest.mark.parametrize("bad_seq", [-1, -5, "0", None, 1.5, True])
    def test_invalid_ack_seq_is_ignored(self, bad_seq):
        pb = Playback()
        pb.sent(0, 0, "a")
        pb.ack(0, bad_seq)  # type: ignore[arg-type]
        assert pb.heard(0) == ""

    def test_negative_ack_never_regresses(self):
        pb = Playback()
        pb.sent(0, 0, "a")
        pb.ack(0, 0)
        pb.ack(0, -3)
        assert pb.heard(0) == "a"


class TestPlaybackInterrupt:
    def _played(self) -> Playback:
        pb = Playback()
        for seq, text in enumerate(["Hello", ", ", "world", "!"]):
            pb.sent(0, seq, text)
        pb.ack(0, 1)
        return pb

    def test_interrupt_returns_the_heard_prefix(self):
        pb = self._played()
        assert pb.interrupt(0) == "Hello, "
        assert pb.interrupt(0) == "Hello, "

    def test_interrupt_freezes_history(self):
        pb = self._played()
        pb.interrupt(0)
        pb.ack(0, 3)
        assert pb.heard(0) == "Hello, "

    def test_late_chunks_after_interrupt_do_not_raise_or_play(self):
        pb = self._played()
        pb.interrupt(0)
        pb.sent(0, 2, "world")
        pb.sent(0, 3, "!")
        pb.ack(0, 3)
        assert pb.heard(0) == "Hello, "

    def test_interrupt_before_any_ack_returns_empty(self):
        pb = Playback()
        pb.sent(0, 0, "Hello")
        assert pb.interrupt(0) == ""
        assert pb.heard(0) == ""

    def test_interrupt_after_full_acknowledgement_returns_everything(self):
        pb = Playback()
        pb.sent(0, 0, "Hi")
        pb.sent(0, 1, " there")
        pb.ack(0, 1)
        assert pb.interrupt(0) == "Hi there"
        assert pb.heard(0) == "Hi there"

    def test_interrupt_unknown_turn_returns_empty(self):
        pb = Playback()
        assert pb.interrupt(7) == ""
        assert pb.tracked_turns == ()

    @pytest.mark.parametrize("bad_turn", [-1, "0", None, 1.5, True])
    def test_interrupt_invalid_turn_returns_empty(self, bad_turn):
        pb = Playback()
        pb.sent(0, 0, "a")
        pb.ack(0, 0)
        assert pb.interrupt(bad_turn) == ""  # type: ignore[arg-type]
        assert pb.heard(0) == "a"

    def test_interrupting_one_turn_leaves_others_playable(self):
        pb = Playback()
        pb.sent(0, 0, "first")
        pb.sent(1, 0, "second")
        pb.ack(0, 0)
        pb.interrupt(0)
        pb.ack(1, 0)
        assert pb.heard(0) == "first"
        assert pb.heard(1) == "second"


class TestPlaybackBounds:
    def test_turn_history_is_bounded(self):
        pb = Playback(max_turns=3)
        for turn in range(10):
            pb.sent(turn, 0, f"turn {turn}")
            pb.ack(turn, 0)
        assert len(pb.tracked_turns) == 3
        assert pb.tracked_turns == (7, 8, 9)
        assert pb.heard(9) == "turn 9"
        assert pb.heard(0) == ""

    def test_running_turn_survives_while_old_ones_are_dropped(self):
        pb = Playback(max_turns=2)
        pb.sent(0, 0, "old")
        pb.sent(1, 0, "current")
        pb.sent(1, 1, "!")
        assert pb.heard(1) == ""
        pb.ack(1, 1)
        assert pb.heard(1) == "current!"
        assert pb.tracked_turns == (0, 1)
        pb.sent(2, 0, "new")
        assert pb.tracked_turns == (1, 2)

    def test_fragment_count_is_bounded(self):
        pb = Playback(max_fragments_per_turn=2)
        pb.sent(0, 0, "a")
        pb.sent(0, 1, "b")
        with pytest.raises(ValueError):
            pb.sent(0, 2, "c")
        pb.ack(0, 1)
        assert pb.heard(0) == "ab"

    @pytest.mark.parametrize(
        "kwargs", [{"max_turns": 0}, {"max_fragments_per_turn": 0}]
    )
    def test_zero_limits_are_rejected(self, kwargs):
        with pytest.raises(ValueError):
            Playback(**kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [{"max_turns": "3"}, {"max_fragments_per_turn": 1.5}, {"max_turns": True}],
    )
    def test_non_integer_limits_are_rejected(self, kwargs):
        with pytest.raises(TypeError):
            Playback(**kwargs)
