"""Causal features for a learned end-of-turn score.

Everything here uses only audio and text available at the decision time: the
streaming transcript so far, the sound just before the current silence, earlier
pauses in the same turn and how long the silence has lasted. The model is a
plain logistic regression so it can run inside the audio loop.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .turns import _CONTINUATION_WORDS

SR = 16000
WEIGHTS = Path(__file__).with_name("eot_weights.json")
TREES = Path(__file__).with_name("fused_trees.json")
HOP = 160
WINDOW = 640

_CLOSERS = frozenset(
    "yes yeah no nope okay ok thanks thank please right sure correct bye goodbye "
    "that's it all good great fine".split()
)
_NUMBERS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty "
    "sixty seventy eighty ninety hundred thousand oh".split()
)
# Last words frequent enough in ordinary speech to carry their own weight.
_LAST = (
    "the a an and or but so to of in on for with at my your is are was it that "
    "this i you we they um uh like just be have has can could would will if when "
    "because then well yes yeah no okay please thanks you're i'm it's me do not "
    "what how number".split()
)

NAMES = (
    ["bias", "silence", "log_silence", "silence_sq", "words", "one_word", "no_words"]
    + ["continuation", "closer", "number", "holds", "mean_hold", "max_hold"]
    + ["elapsed", "rms_tail", "rms_slope", "pitch_slope", "pitch_tail", "voiced_tail"]
    + ["agent_question", "silence_x_continuation", "silence_x_number"]
    + [f"last={word}" for word in _LAST]
)


def pitch(frame: np.ndarray) -> float:
    """Fundamental frequency in Hz by autocorrelation, or 0 when unvoiced."""
    x = frame - frame.mean()
    energy = float(x @ x)
    if energy < 1e-4:
        return 0.0
    spectrum = np.fft.rfft(x, 2 * len(x))
    corr = np.fft.irfft(spectrum * np.conj(spectrum))[: len(x)]
    lo, hi = SR // 400, SR // 70
    lag = lo + int(np.argmax(corr[lo:hi]))
    return SR / lag if corr[lag] > 0.3 * corr[0] else 0.0


def tail_features(audio: np.ndarray) -> list[float]:
    """Loudness and pitch of the last 800 ms of speech before a silence."""
    if len(audio) < WINDOW:
        return [0.0] * 5
    tail = audio[-int(0.8 * SR) :]
    frames = [tail[i : i + WINDOW] for i in range(0, len(tail) - WINDOW + 1, HOP * 2)]
    rms = np.array([20 * np.log10(np.sqrt(np.mean(f**2)) + 1e-5) for f in frames])
    whole = 20 * np.log10(np.sqrt(np.mean(audio**2)) + 1e-5)
    t = np.arange(len(rms)) * HOP * 2 / SR
    rms_slope = float(np.polyfit(t, rms, 1)[0]) / 50 if len(rms) > 2 else 0.0
    f0 = np.array([pitch(f) for f in frames])
    voiced = f0 > 0
    slope = level = 0.0
    if voiced.sum() > 3:
        log_f0 = np.log2(f0[voiced])
        slope = float(np.clip(np.polyfit(t[voiced], log_f0, 1)[0], -3, 3))
        earlier = audio[: -len(tail)][-SR * 4 :]
        ref = [
            pitch(earlier[i : i + WINDOW])
            for i in range(0, len(earlier) - WINDOW + 1, HOP * 8)
        ]
        ref = [v for v in ref if v > 0]
        if ref:
            level = float(np.clip(log_f0[-3:].mean() - np.log2(np.median(ref)), -1, 1))
    return [
        float(np.clip((rms[-5:].mean() - whole) / 20, -2, 2)),
        float(np.clip(rms_slope, -2, 2)),
        slope,
        level,
        float(voiced.mean()),
    ]


def features(
    text: str,
    silence: float,
    tail: list[float],
    holds: list[float],
    elapsed: float,
    agent_question: bool,
) -> np.ndarray:
    """One feature row. Durations are in seconds, ``text`` is the partial so far."""
    words = text.lower().split()
    last = words[-1] if words else ""
    continuation = float(last in _CONTINUATION_WORDS)
    number = float(last in _NUMBERS)
    values = [
        1.0,
        silence,
        float(np.log(silence + 0.05)),
        silence * silence,
        min(len(words), 30) / 10,
        float(len(words) == 1),
        float(not words),
        continuation,
        float(last in _CLOSERS),
        number,
        min(len(holds), 6) / 3,
        float(np.mean(holds)) if holds else 0.0,
        max(holds) if holds else 0.0,
        min(elapsed, 30) / 10,
        *tail,
        float(agent_question),
        silence * continuation,
        silence * number,
    ]
    return np.array(values + [float(last == word) for word in _LAST], dtype=np.float32)


def fit(x: np.ndarray, y: np.ndarray, weight: np.ndarray, ridge: float = 1.0):
    """Weighted ridge logistic regression by Newton steps."""
    beta = np.zeros(x.shape[1])
    penalty = np.full(x.shape[1], ridge)
    penalty[0] = 0.0
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        gradient = x.T @ (weight * (p - y)) + penalty * beta
        hessian = (x * (weight * p * (1 - p))[:, None]).T @ x + np.diag(penalty + 1e-6)
        step = np.linalg.solve(hessian, gradient)
        beta -= step
        if np.abs(step).max() < 1e-6:
            break
    return beta


def predict(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))


class LearnedEndpoint:
    """Run the fitted score inside the audio loop.

    The operating point is the one EOT-Bench selected for a 10% false-cutoff
    budget. The runtime counts silence from the voice detector, which switches
    off about 100 ms after speech really stops, so live delays run that much
    longer than the benchmark's.
    """

    THRESHOLD = 0.70
    MIN_SILENCE_MS = 600
    TIMEOUT_MS = 2500
    KEEP = SR * 20

    def __init__(self, path: Path = WEIGHTS):
        saved = json.loads(path.read_text())
        if saved["features"] != NAMES:
            raise ValueError("endpoint weights do not match the feature list")
        self.beta = np.array(saved["weights"])
        self.reset()

    def reset(self) -> None:
        self.audio = np.zeros(0, dtype=np.float32)
        self.holds: list[float] = []
        self.speech_end = self.seen = 0
        self.onset = None
        self.tail = None

    def accept(self, samples: np.ndarray, active: bool) -> None:
        self.audio = np.concatenate([self.audio, samples])[-self.KEEP :]
        self.seen += len(samples)
        if active:
            if self.onset is None:
                self.onset = self.seen - len(samples)
            self.speech_end = self.seen
            self.tail = None

    def resumed(self, pause_ms: float) -> None:
        self.holds.append(pause_ms / 1000)

    def delay_ms(self, text: str, silence_ms: float, agent_question: bool) -> int:
        """Silence at which to commit: now if the score allows, else the timeout."""
        if silence_ms < self.MIN_SILENCE_MS or self.onset is None:
            return self.TIMEOUT_MS
        if self.tail is None:
            end = len(self.audio) - (self.seen - self.speech_end)
            self.tail = tail_features(self.audio[: max(end, 0)])
        row = features(
            text,
            silence_ms / 1000,
            self.tail,
            self.holds,
            (self.speech_end - self.onset) / SR,
            agent_question,
        )
        done = predict(self.beta, row) >= self.THRESHOLD
        return int(silence_ms) if done else self.TIMEOUT_MS


class FusedEndpoint(LearnedEndpoint):
    """SmartTurn's score plus Cadence's context, judged by boosted trees.

    Needs the SmartTurn model and the ``smartturn`` extra, and raises when a
    session starts without them.
    """

    # EOT-Bench operating point at a 10% false-cutoff budget.
    THRESHOLD = 0.75
    MIN_SILENCE_MS = 200
    TIMEOUT_MS = 2500
    STEP_MS = 90

    def __init__(self, trees: Path = TREES):
        from .smart_turn import SmartTurn

        saved = json.loads(trees.read_text())
        self.base = saved["base"]
        self.trees = saved["trees"]
        self.model = SmartTurn()
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.checked = -self.STEP_MS

    def score(self, row: np.ndarray) -> float:
        total = self.base
        for tree in self.trees:
            node = 0
            while not tree["leaf"][node]:
                below = row[tree["feature"][node]] <= tree["threshold"][node]
                node = tree["left" if below else "right"][node]
            total += tree["value"][node]
        return float(1 / (1 + np.exp(-total)))

    def delay_ms(self, text: str, silence_ms: float, agent_question: bool) -> int:
        if silence_ms < self.MIN_SILENCE_MS or self.onset is None:
            self.checked = -self.STEP_MS
            return self.TIMEOUT_MS
        if silence_ms - self.checked < self.STEP_MS:
            return self.TIMEOUT_MS
        self.checked = silence_ms
        if self.tail is None:
            end = len(self.audio) - (self.seen - self.speech_end)
            self.tail = tail_features(self.audio[: max(end, 0)])
        context = features(
            text,
            silence_ms / 1000,
            self.tail,
            self.holds,
            (self.speech_end - self.onset) / SR,
            agent_question,
        )
        row = np.concatenate([[self.model(self.audio)], context])
        done = self.score(row) >= self.THRESHOLD
        return int(silence_ms) if done else self.TIMEOUT_MS
