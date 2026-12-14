"""Closed-vocabulary destination recognition for the reservation sandbox.

The streaming recogniser is a general English transducer. On the generated
fixtures it renders the six Indian city names as unrelated English words
("delly", "chinai", "poona", "hyder about", "go"). That is a domain-vocabulary
failure, not a noise failure, so denoising cannot repair it.

This module adds a phonetic slot matcher in front of the dialogue grammar. It
encodes the destination slot of an utterance to a coarse consonant and vowel
key, compares that key with the keys of the known destinations, and accepts a
match only when the best key is close, clearly ahead of the runner-up, and
comparable in length. Anything else returns None and the dialogue asks the
caller to repeat, which is the safe outcome.

Scope and limits:

- English only, twelve destinations, closed vocabulary.
- Tuned and measured on generated speech. No human speaker has been tested.
- It is a slot matcher, not a language model. It cannot decide whether the
  caller actually meant the matched city. The spoken readback and the receipt
  gate remain the only defence against a wrong match.
- A wrong match is possible on heavily corrupted transcripts. The measured
  rate is recorded in results/STRESS.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["DESTINATIONS", "Match", "match", "phone_code", "similarity"]

DESTINATIONS = (
    "Ahmedabad",
    "Bengaluru",
    "Chennai",
    "Delhi",
    "Goa",
    "Hyderabad",
    "Jaipur",
    "Kochi",
    "Kolkata",
    "Lucknow",
    "Mumbai",
    "Pune",
)

# Words that can never be a destination slot even when the recogniser only
# returns that word: interjections, booking verbs, counts, weekdays.
_FILLER = frozenset(
    "a actually again ah and any are at back book booked booking but by "
    "can cancel change confirm day did do fine for from get good hello hey "
    "hi him i in is it its just know like me my never no not now of oh ok okay "
    "on one order please read repeat right say seat seats see she so sorry stop "
    "sure tell that the then there they this to too two um uh up us want was we "
    "what when where which who why will with yeah yes you your".split()
)

_COUNT_WORDS = frozenset(
    "one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty "
    "fifty sixty seventy eighty ninety hundred thousand".split()
)

_DAYS = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday mon tue tues wed "
    "thu thur thurs fri sat sun weekday".split()
)

_LETTER_RE = re.compile(r"[a-z]+")
_THRESHOLD = 0.85
_MARGIN = 0.2
_MAX_WINDOW = 3
_MIN_SINGLE_CHARS = 2


@dataclass(frozen=True)
class Match:
    """A destination accepted by the matcher."""

    destination: str
    score: float
    margin: float
    surface: str


def phone_code(word: str) -> str:
    """Reduce a word to a coarse phonetic key.

    Consonants collapse to their phonetic class, vowels fold to A, doubled
    letters and silent interior h and w disappear. The mapping is crude on
    purpose: it is compared with the same mapping applied to the destination
    names, so small English pronunciation details cancel out.
    """
    text = "".join(_LETTER_RE.findall(word.lower()))
    if not text:
        return ""
    text = text.replace("ph", "f").replace("ck", "k").replace("qu", "k")
    text = text.replace("x", "ks")
    text = re.sub(r"(?<=[a-z])h", "", text)
    text = re.sub(r"(?<=[a-z])w(?=[aeiou])", "", text)
    for source, target in (
        ("c", "k"),
        ("q", "k"),
        ("z", "s"),
        ("v", "f"),
        ("j", "k"),
        ("g", "k"),
        ("d", "t"),
        ("b", "p"),
    ):
        text = text.replace(source, target)
    text = re.sub(r"(.)\1+", r"\1", text)
    folded = re.sub(r"A+", "A", re.sub(r"[aeiouy]", "A", text))
    if folded.startswith("A"):
        folded = "A" + folded[1:].lstrip("A")
    else:
        folded = folded.lstrip("A")
    return folded.rstrip("A") if len(folded) > 2 else folded


def _distance(left: str, right: str) -> int:
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b))
            )
        previous = current
    return previous[-1]


def similarity(left: str, right: str) -> float:
    """Normalised edit similarity of two phonetic keys, in [0, 1]."""
    if not left or not right:
        return 0.0
    return 1 - _distance(left, right) / max(len(left), len(right))


_KEYS = tuple((name, phone_code(name)) for name in DESTINATIONS)


def _words(text: str) -> list[str]:
    return _LETTER_RE.findall((text or "").lower())


_SLOT_MARKERS = ("to", "for", "at", "in")


def _slot(words: list[str]) -> list[str]:
    """Return the likely destination slot of an utterance.

    The destination follows a preposition: "seats to Delhi", "tickets for
    Delhi", "book in Delhi". The last marker wins, so "from Pune to Delhi"
    resolves to Delhi. A spoken correction ("Actually Mumbai") has no marker,
    so the whole utterance is the slot when it is short enough. Both are
    stripped of fillers, counts and days.
    """
    if "to" in words:
        start = len(words) - words[::-1].index("to")
    else:
        marker = next(
            (i for i, word in enumerate(words) if word in ("for", "at", "in")), None
        )
        start = marker + 1 if marker is not None else 0
    slot = words[start:]
    kept = [w for w in slot if w not in _FILLER and w not in _COUNT_WORDS]
    return [w for w in kept if w not in _DAYS]


def match(text: str) -> Match | None:
    """Return the destination a transcript most likely names, or None."""
    words = _words(text)
    if not words:
        return None
    slot = _slot(words)
    if not slot or len(slot) > _MAX_WINDOW:
        return None
    surface = " ".join(slot)
    if any(char.isdigit() for char in surface):
        return None
    key = phone_code("".join(slot))
    if len(key) < 2:
        return None
    if len(slot) == 1 and (len(slot[0]) < _MIN_SINGLE_CHARS):
        return None
    ranked = sorted(
        ((similarity(key, canonical), name) for name, canonical in _KEYS),
        reverse=True,
    )
    score, destination = ranked[0]
    margin = score - ranked[1][0]
    if score < _THRESHOLD or margin < _MARGIN:
        return None
    if abs(len(key) - len(phone_code(destination))) > 1:
        return None
    if len(slot) == 1 and score < 1.0:
        return None
    return Match(destination, round(score, 3), round(margin, 3), surface)
