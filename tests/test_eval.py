"""Normalization, edit alignment and error-rate metrics."""

import pytest

from cadence.eval import (
    bootstrap_ci,
    cer,
    corpus_wer,
    normalize,
    score,
    utterance_wer,
)


def test_normalize_folds_case_and_punctuation():
    assert normalize("Book 15 seats to Delhi on Tuesday.") == [
        "book",
        "15",
        "seats",
        "to",
        "delhi",
        "on",
        "tuesday",
    ]


def test_normalize_folds_number_words_to_digits():
    assert normalize("fifteen") == ["15"]
    assert normalize("fifty") == ["50"]
    assert normalize("twenty five") == ["25"]
    assert normalize("twenty-five") == ["25"]
    assert normalize("FIFTEEN seats") == ["15", "seats"]


def test_confusable_numbers_stay_distinct():
    assert normalize("fifteen") != normalize("fifty")
    assert score("book 15 seats", "book 50 seats").substitutions == 1


def test_exact_match_has_no_edits():
    counts = score("book fifteen seats to chennai", "Book 15 seats to Chennai.")
    assert counts.errors == 0
    assert counts.reference_length == 5


def test_substitutions_insertions_and_deletions_are_separated():
    counts = score("book two seats to delhi", "book two seats to mumbai please")
    assert counts.substitutions == 1
    assert counts.insertions == 1
    assert counts.deletions == 0
    assert score("book two seats to delhi", "book two seats").deletions == 2


def test_utterance_wer_and_corpus_wer_agree_on_one_utterance():
    reference = "book eight seats to pune on saturday"
    hypothesis = "book eight seats to poona on saturday"
    assert utterance_wer(reference, hypothesis) == pytest.approx(1 / 7)
    summary = corpus_wer([(reference, hypothesis)])
    assert summary["wer"] == pytest.approx(0.1429, abs=1e-4)
    assert summary["substitutions"] == 1


def test_empty_hypothesis_counts_every_word_as_deleted():
    counts = score("book two seats to delhi", "")
    assert counts.deletions == 5
    assert counts.rate == 1.0


def test_cer_is_character_level_and_bounded():
    assert cer("chennai", "chennai") == 0.0
    assert 0.0 < cer("chennai", "chinai") < 1.0
    assert cer("", "") == 0.0


def test_bootstrap_ci_is_deterministic_and_brackets_the_point():
    clusters = [[1.0, 0.0], [1.0], [0.0, 0.0], [1.0]]
    first = bootstrap_ci(clusters, iterations=200, seed=7)
    second = bootstrap_ci(clusters, iterations=200, seed=7)
    assert first == second
    assert first["low"] <= first["mean"] <= first["high"]
    assert first["mean"] == pytest.approx(0.5)


def test_bootstrap_ci_handles_empty_input():
    assert bootstrap_ci([]) == {"mean": 0.0, "low": 0.0, "high": 0.0}
