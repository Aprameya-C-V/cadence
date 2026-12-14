"""Turn-taking primitives for a streaming voice agent.

Two small, dependency-free pieces of state:

``Endpoint``
    Decides how long to wait after the user's speech before treating the turn
    as finished (endpointing).  Three strategies are supported:

    ``"fixed"``      a constant delay, ignoring both text and timing.
    ``"vad"``        timing only: adapts to the pauses observed so far in the
                     session (voice activity), ignoring what was said.
    ``"adaptive"``   semantics *and* within-session timing: sentence-final
                     punctuation shortens the wait, dangling clauses or filler
                     words lengthen it, and the observed pause history scales
                     the result.

``Playback``
    Accounts for the chunks the agent has spoken.  Chunks are numbered per
    turn starting at ``seq=0`` and concatenate exactly.  Acknowledgements are
    cumulative, stale or impossible acknowledgements are ignored, and an
    interrupted turn freezes the history of what the listener actually heard.

Both classes bound their memory: a fixed-size pause window for the detector
and a bounded number of turns/fragments for playback accounting.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from statistics import median

__all__ = ["STRATEGIES", "Endpoint", "Playback"]

# Delay bounds shared by every strategy, in milliseconds.
MIN_DELAY_MS = 120
MAX_DELAY_MS = 2000

# "fixed" always waits this long.
FIXED_DELAY_MS = 500

# "adaptive" centres on this delay before semantics and timing are applied.
BASE_DELAY_MS = 500

# "vad" fallback before any pause has been observed in the session.
VAD_BASE_MS = 400
VAD_PAUSE_SCALE = 1.1

# How many recent pauses feed the timing model (memory bound).
PAUSE_WINDOW = 32

# The pause length treated as "normal" for this session.
NOMINAL_PAUSE_MS = 300
TIMING_SCALE_MIN = 0.7
TIMING_SCALE_MAX = 1.9

# Semantic multipliers.
_SENTENCE_FINAL = 0.6  # "Done." / "Thanks!" -> the user is finished
_QUESTION_FINAL = 0.75  # "Can you check?" -> answered by a reply, not more speech
_CLAUSE_BREAK = 1.5  # "First," / "because -" -> clearly mid-turn
_CONTINUATION_WORD = 1.4  # "...and" / "um" -> almost certainly mid-turn

_TRAILING_CLOSERS = "\"')]}\u201d\u2019"

_CONTINUATION_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "also",
        "although",
        "are",
        "as",
        "at",
        "because",
        "but",
        "by",
        "for",
        "from",
        "he",
        "her",
        "him",
        "his",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "just",
        "let",
        "like",
        "maybe",
        "my",
        "of",
        "on",
        "or",
        "our",
        "plus",
        "really",
        "she",
        "so",
        "than",
        "that",
        "the",
        "their",
        "then",
        "they",
        "though",
        "to",
        "uh",
        "um",
        "er",
        "ah",
        "hmm",
        "well",
        "we",
        "were",
        "when",
        "which",
        "while",
        "with",
        "without",
        "was",
        "you",
        "your",
    }
)

STRATEGIES: tuple[str, ...] = ("fixed", "vad", "adaptive")


def _clamp_delay(ms: float) -> int:
    """Round and clamp a proposed delay into the supported range."""
    value = round(ms)
    if value < MIN_DELAY_MS:
        return MIN_DELAY_MS
    if value > MAX_DELAY_MS:
        return MAX_DELAY_MS
    return value


def _semantic_multiplier(text: str) -> float:
    """How likely the utterance is to continue, from its shape alone.

    Values below ``1.0`` mean "probably finished", above ``1.0`` mean
    "probably still talking".  Pure whitespace is neutral.
    """
    stripped = text.strip()
    if not stripped:
        return 1.0

    core = stripped.rstrip(_TRAILING_CLOSERS).rstrip()
    if not core:
        return 1.0
    if core.endswith("?"):
        return _QUESTION_FINAL
    if core.endswith((".", "!")):
        return _SENTENCE_FINAL
    if core.endswith((",", ";", ":", "-", "\u2013", "\u2014", "\u2026")):
        return _CLAUSE_BREAK

    last = core.rsplit(None, 1)[-1].strip(".,!?;:\"'").lower()
    if last in _CONTINUATION_WORDS:
        return _CONTINUATION_WORD
    return 1.0


class Endpoint:
    """Adaptive pause detector.

    ``observe_pause`` feeds it real pauses measured during the session (for
    example the silence after a barge-in, or a pause the user resumed from).
    ``delay_ms`` then answers "how long should I wait after this much text?".
    """

    __slots__ = ("_pauses", "_strategy")

    STRATEGIES = STRATEGIES

    def __init__(self, strategy: str) -> None:
        if not isinstance(strategy, str):
            raise TypeError("strategy must be a str")
        normalized = strategy.strip().lower()
        if normalized not in STRATEGIES:
            raise ValueError(
                f"unknown strategy {strategy!r}; expected one of "
                f"{', '.join(STRATEGIES)}"
            )
        self._strategy = normalized
        self._pauses: deque[int] = deque(maxlen=PAUSE_WINDOW)

    @property
    def strategy(self) -> str:
        """The normalized strategy name."""
        return self._strategy

    @property
    def pauses(self) -> tuple[int, ...]:
        """The pause history feeding the timing model, oldest first."""
        return tuple(self._pauses)

    def observe_pause(self, ms: float) -> None:
        """Record an observed pause (in milliseconds).

        Invalid measurements (negative, non-finite, not a number) are ignored
        rather than raised: this sits in the audio path and must not break a
        live session.  The history is bounded to ``PAUSE_WINDOW`` samples.
        """
        if isinstance(ms, bool) or not isinstance(ms, (int, float)):
            return
        if isinstance(ms, int):
            if ms < 0:
                return
            self._pauses.append(ms)
            return
        if math.isnan(ms) or math.isinf(ms) or ms < 0:
            return
        self._pauses.append(round(ms))

    def reset(self) -> None:
        """Forget the observed pauses, starting a fresh session."""
        self._pauses.clear()

    def delay_ms(self, text: str) -> int:
        """Milliseconds to wait before committing ``text`` as a finished turn."""
        if not isinstance(text, str):
            raise TypeError("text must be a str")

        if self._strategy == "fixed":
            return FIXED_DELAY_MS

        if self._strategy == "vad":
            baseline = self._pause_baseline(VAD_BASE_MS)
            return _clamp_delay(baseline * VAD_PAUSE_SCALE)

        delay = BASE_DELAY_MS * _semantic_multiplier(text) * self._timing_scale()
        return _clamp_delay(delay)

    def _pause_baseline(self, fallback: int) -> float:
        if not self._pauses:
            return float(fallback)
        return float(median(self._pauses))

    def _timing_scale(self) -> float:
        """Scale the base delay by how this speaker has been pausing."""
        if not self._pauses:
            return 1.0
        scale = median(self._pauses) / NOMINAL_PAUSE_MS
        if scale < TIMING_SCALE_MIN:
            return TIMING_SCALE_MIN
        if scale > TIMING_SCALE_MAX:
            return TIMING_SCALE_MAX
        return scale


@dataclass(slots=True)
class _TurnState:
    """Mutable per-turn playback bookkeeping."""

    fragments: list[str] = field(default_factory=list)
    next_seq: int = 0
    ack_seq: int = -1
    interrupted: bool = False
    frozen: str | None = None

    def heard(self) -> str:
        if self.frozen is not None:
            return self.frozen
        if self.ack_seq < 0:
            return ""
        return "".join(self.fragments[: self.ack_seq + 1])


class Playback:
    """Cumulative accounting for spoken chunks.

    Chunks arrive through :meth:`sent` in strict per-turn order (``seq`` starts
    at ``0`` and increments by one).  The listener confirms progress with
    :meth:`ack`, which is cumulative: acking ``seq=3`` means ``0..3`` were
    heard.  Stale or impossible acknowledgements (unknown turn, unsent chunk,
    going backwards, after an interruption) are ignored.

    :meth:`interrupt` freezes a turn at the prefix the listener actually heard
    and returns that text; nothing later can change ``heard`` for that turn.
    """

    __slots__ = ("_max_fragments_per_turn", "_max_turns", "_turns")

    def __init__(self, max_turns: int = 64, max_fragments_per_turn: int = 1024) -> None:
        if isinstance(max_turns, bool) or not isinstance(max_turns, int):
            raise TypeError("max_turns must be an int")
        if isinstance(max_fragments_per_turn, bool) or not isinstance(
            max_fragments_per_turn, int
        ):
            raise TypeError("max_fragments_per_turn must be an int")
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if max_fragments_per_turn < 1:
            raise ValueError("max_fragments_per_turn must be >= 1")
        self._turns: dict[int, _TurnState] = {}
        self._max_turns = max_turns
        self._max_fragments_per_turn = max_fragments_per_turn

    @property
    def tracked_turns(self) -> tuple[int, ...]:
        """Turn ids still held in memory, oldest first."""
        return tuple(self._turns)

    def sent(self, turn: int, seq: int, text: str) -> None:
        """Record that fragment ``text`` was sent as chunk ``seq`` of ``turn``."""
        turn = self._check_turn(turn)
        seq = self._check_seq(seq)
        if not isinstance(text, str):
            raise TypeError("text must be a str")

        state = self._turns.get(turn)
        if state is None:
            if seq != 0:
                raise ValueError(f"turn {turn} must start at seq 0, got {seq}")
            state = _TurnState()
            self._register(turn, state)
        elif state.interrupted:
            # The turn's history is frozen; late chunks are no longer audible.
            return

        if seq < state.next_seq:
            if state.fragments[seq] == text:
                return  # identical retry, already recorded
            raise ValueError(f"conflicting text for turn {turn} seq {seq}")
        if seq > state.next_seq:
            raise ValueError(
                f"out-of-order chunk for turn {turn}: expected seq "
                f"{state.next_seq}, got {seq}"
            )
        if len(state.fragments) >= self._max_fragments_per_turn:
            raise ValueError(
                f"turn {turn} exceeded {self._max_fragments_per_turn} fragments"
            )

        state.fragments.append(text)
        state.next_seq += 1

    def ack(self, turn: int, seq: int) -> None:
        """Acknowledge that everything up to and including ``seq`` was heard."""
        state = self._lookup(turn)
        if state is None or state.interrupted:
            return
        if isinstance(seq, bool) or not isinstance(seq, int):
            return
        if seq < 0 or seq >= state.next_seq:
            return  # not a chunk we have sent: impossible acknowledgement
        if seq <= state.ack_seq:
            return  # stale: already known to be heard
        state.ack_seq = seq

    def interrupt(self, turn: int) -> str:
        """Freeze ``turn`` and return the text the listener heard before it.

        Idempotent: interrupting an already interrupted (or unknown) turn
        returns the same prefix / an empty string and changes nothing.
        """
        state = self._lookup(turn)
        if state is None:
            return ""
        if state.frozen is not None:
            return state.frozen
        spoken = state.heard()
        state.frozen = spoken
        state.interrupted = True
        # Only the heard prefix matters now; drop the unplayed tail.
        state.fragments = state.fragments[: state.ack_seq + 1]
        return spoken

    def heard(self, turn: int) -> str:
        """The exact concatenation of the chunks heard so far for ``turn``."""
        state = self._lookup(turn)
        if state is None:
            return ""
        return state.heard()

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _check_turn(turn: int) -> int:
        if isinstance(turn, bool) or not isinstance(turn, int):
            raise TypeError("turn must be an int")
        if turn < 0:
            raise ValueError("turn must be >= 0")
        return turn

    @staticmethod
    def _check_seq(seq: int) -> int:
        if isinstance(seq, bool) or not isinstance(seq, int):
            raise TypeError("seq must be an int")
        if seq < 0:
            raise ValueError("seq must be >= 0")
        return seq

    def _lookup(self, turn: int) -> _TurnState | None:
        if isinstance(turn, bool) or not isinstance(turn, int):
            return None
        return self._turns.get(turn)

    def _register(self, turn: int, state: _TurnState) -> None:
        self._turns[turn] = state
        while len(self._turns) > self._max_turns:
            # Insertion ordered, so the first key is the oldest turn.
            del self._turns[next(iter(self._turns))]
