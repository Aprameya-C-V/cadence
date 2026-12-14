"""Decide whether speech heard during a reply should stop it.

Three things can reach the microphone while the agent talks: a real
interruption, a short acknowledgement, and the agent's own voice leaking back.
These rules use only the live transcript, the amount of voiced audio and the
text being played.
"""

from __future__ import annotations

import re

from .booking import parse_details

BACKCHANNELS = frozenset(
    "yeah yes yep ok okay o k right mm hmm mhm uh huh sure i see cool".split()
)
# Words that should stop playback as soon as they are heard.
COMMANDS = frozenset("stop wait cancel hold".split())
# Acknowledgements measured on the runtime fixtures stayed under 560 ms.
SHORT_MS = 640
# Unrecognised speech this long still interrupts, whatever the language.
LONG_MS = 1600


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def novel(heard: list[str], reply: str) -> list[str]:
    """Words that the reply being played cannot explain.

    The last word of a partial transcript may be cut off, so it also matches as
    the start of a reply word.
    """
    spoken = set(words(reply))
    out = [w for w in heard[:-1] if w not in spoken]
    if heard and not any(s.startswith(heard[-1]) for s in spoken):
        out.append(heard[-1])
    return out


def should_interrupt(text: str, voiced_ms: int, reply: str) -> bool:
    """Called on every frame of speech while a reply is playing."""
    heard = words(text)
    if not heard:
        return voiced_ms >= LONG_MS
    new = [w for w in novel(heard, reply) if w not in BACKCHANNELS]
    if any(w in COMMANDS for w in new):
        return True
    return voiced_ms >= SHORT_MS and len(new) >= 2


def should_ignore(text: str, voiced_ms: int, reply: str) -> bool:
    """Called when an utterance ends while a reply is still playing."""
    heard = words(text)
    if not heard:
        return True
    new = novel(heard, reply)
    if not new or (len(heard) > 1 and len(new) / len(heard) <= 0.25):
        return True  # the agent hearing itself
    if voiced_ms >= SHORT_MS:
        return False
    # The recogniser turns brief murmurs into stray words, so a short utterance
    # over a reply counts only if it clearly asks for something.
    if any(w in COMMANDS or w == "no" for w in heard):
        return False
    return not parse_details(text, lexicon=True)
