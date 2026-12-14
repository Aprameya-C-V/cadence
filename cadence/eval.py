"""Text normalization and recognition metrics shared by the benchmarks.

Every earlier benchmark compared a transcript with a hand-built reference and
counted raw token edits. That treats "15" and "fifteen" as different words and
inflated word error for every engine that spells numbers out. This module
normalizes both sides before scoring and reports corpus and utterance word
error, character error, and substitution, insertion and deletion counts.

Normalization keeps genuinely different values apart: fifteen and fifty stay
distinct because each maps to its own digit string. Nothing is fuzzy-matched,
so a misspelled city still counts as an error here.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

__all__ = [
    "Counts",
    "bootstrap_ci",
    "cer",
    "corpus_wer",
    "normalize",
    "score",
    "utterance_wer",
]

_UNITS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}
_TEENS = {
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_NUMBER = {**_UNITS, **_TEENS, **_TENS}
_PUNCT = re.compile(r"[^a-z0-9 ]+")


@dataclass(frozen=True)
class Counts:
    """Edit counts between a reference and a hypothesis."""

    substitutions: int
    insertions: int
    deletions: int
    reference_length: int

    @property
    def errors(self) -> int:
        return self.substitutions + self.insertions + self.deletions

    @property
    def rate(self) -> float:
        return self.errors / self.reference_length if self.reference_length else 0.0


def normalize(text: str) -> list[str]:
    """Lowercase, strip punctuation and fold number words to digits."""
    lowered = (text or "").lower().replace("\u2019", "").replace("'", "")
    lowered = lowered.replace("-", " ")
    words = _PUNCT.sub(" ", lowered).split()
    tokens: list[str] = []
    index = 0
    while index < len(words):
        word = words[index]
        if word in _TENS:
            value = _TENS[word]
            nxt = words[index + 1] if index + 1 < len(words) else ""
            if nxt in _UNITS and _UNITS[nxt] < 10:
                value += _UNITS[nxt]
                index += 1
            tokens.append(str(value))
        elif word in _NUMBER:
            tokens.append(str(_NUMBER[word]))
        else:
            tokens.append(word)
        index += 1
    return tokens


def _align(reference: list[str], hypothesis: list[str]) -> Counts:
    """Levenshtein alignment returning substitution, insertion and deletion counts."""
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    cost = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(cols):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            same = reference[i - 1] == hypothesis[j - 1]
            cost[i][j] = min(
                cost[i - 1][j - 1] + (0 if same else 1),
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
            )
    subs = ins = dels = 0
    i, j = len(reference), len(hypothesis)
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i][j] == cost[i - 1][j - 1] + (
            0 if reference[i - 1] == hypothesis[j - 1] else 1
        ):
            if reference[i - 1] != hypothesis[j - 1]:
                subs += 1
            i -= 1
            j -= 1
        elif i > 0 and cost[i][j] == cost[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return Counts(subs, ins, dels, len(reference))


def score(reference: str, hypothesis: str) -> Counts:
    """Edit counts after normalizing both sides."""
    return _align(normalize(reference), normalize(hypothesis))


def utterance_wer(reference: str, hypothesis: str) -> float:
    """Word error for one utterance, in [0, 1] and above 1 when over-generated."""
    return score(reference, hypothesis).rate


def corpus_wer(pairs) -> dict[str, float | int]:
    """Aggregate counts over (reference, hypothesis) pairs."""
    total = Counts(0, 0, 0, 0)
    for reference, hypothesis in pairs:
        counts = score(reference, hypothesis)
        total = Counts(
            total.substitutions + counts.substitutions,
            total.insertions + counts.insertions,
            total.deletions + counts.deletions,
            total.reference_length + counts.reference_length,
        )
    return {
        "wer": round(total.rate, 4),
        "substitutions": total.substitutions,
        "insertions": total.insertions,
        "deletions": total.deletions,
        "reference_words": total.reference_length,
    }


def bootstrap_ci(
    clusters: list[list[float]],
    iterations: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Percentile bootstrap over clusters, for a mean statistic.

    Resamples whole clusters with replacement so repeated utterances from one
    prompt or speaker do not count as independent evidence. Returns the point
    estimate and the percentile interval of the mean.
    """
    if not clusters or not any(clusters):
        return {"mean": 0.0, "low": 0.0, "high": 0.0}

    def mean(flat: list[float]) -> float:
        return sum(flat) / len(flat) if flat else 0.0

    point = mean([value for cluster in clusters for value in cluster])
    generator = random.Random(seed)
    samples = []
    for _ in range(iterations):
        picked = [clusters[generator.randrange(len(clusters))] for _ in clusters]
        samples.append(mean([value for cluster in picked for value in cluster]))
    samples.sort()
    low = samples[int(alpha / 2 * iterations)]
    high = samples[min(iterations - 1, int((1 - alpha / 2) * iterations))]
    return {"mean": round(point, 4), "low": round(low, 4), "high": round(high, 4)}


def cer(reference: str, hypothesis: str) -> float:
    """Character error rate over normalized text without spaces."""
    ref = "".join(normalize(reference))
    hyp = "".join(normalize(hypothesis))
    if not ref:
        return 0.0 if not hyp else 1.0
    cost = _align(list(ref), list(hyp))
    return cost.errors / len(ref)
