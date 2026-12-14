"""Voice-controlled configuration for a single session, grounded in replay measurements."""

import re
from dataclasses import dataclass
from pathlib import Path

from .analysis import analyze, rank

ROOT = Path(__file__).resolve().parents[1] / "results"
WORDS = dict(
    zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
        range(20),
        strict=True,
    )
)
WORDS.update(
    dict(
        zip(
            "twenty thirty forty fifty sixty seventy eighty ninety".split(),
            range(20, 100, 10),
            strict=True,
        )
    )
)


def budget(text):
    digits = re.findall(r"\b\d+\b", text)
    if digits:
        if len(digits) != 1 or re.search(r"\d[.]\d|\-\d", text):
            return -1
        return int(digits[0])
    total = chunk = 0
    for word in text.replace("-", " ").split():
        if word in WORDS:
            chunk += WORDS[word]
        elif word == "hundred":
            chunk *= 100
        elif word == "thousand":
            total += chunk * 1000
            chunk = 0
    return total + chunk or None


@dataclass(frozen=True)
class Choice:
    strategy: str
    speculate: bool

    def spoken(self):
        return f"{'voice activity' if self.strategy == 'vad' else self.strategy} with speculation {'on' if self.speculate else 'off'}"


class Tuner:
    def __init__(self, current):
        self.current = current
        self.previous = None
        self.limit = 1100
        self.allow = True
        self.both = False
        self.pending = None
        self.revision = 0
        self.trials = [
            analyze(ROOT / name) for name in ("replay-quiet.jsonl", "m4-replay.jsonl")
        ]

    def handle(self, text):
        text = text.lower().strip(" .?!").replace(",", "")
        if text in ("confirm", "confirm change", "confirm the change", "apply change"):
            if not self.pending:
                return "No pending change."
            if self.pending == self.current:
                self.pending = None
                return "That configuration is already active."
            self.previous, self.current, self.pending = self.current, self.pending, None
            self.revision += 1
            return f"Applied {self.current.spoken()} to this session."
        if text in (
            "undo",
            "undo change",
            "roll back",
            "rollback",
            "roll back the change",
        ):
            self.pending = None
            if self.previous is None:
                return "There is no change to undo."
            self.current, self.previous = self.previous, None
            self.revision += 1
            return f"Restored {self.current.spoken()}."
        if text in ("cancel", "cancel change", "never mind"):
            self.pending = None
            return "Proposal cleared."
        if "current settings" in text:
            return f"Current settings are {self.current.spoken()}."
        if "bottleneck" in text or "why" in text:
            if not self.pending:
                return "Ask for a latency budget first."
            row = self.winner()
            return f"On the limiting replay, speech synthesis used {row['synth_ms']} of {row['total_ms']} milliseconds. Model wait was {row['model_ms']} milliseconds."
        if not re.search(
            r"budget|latency|millisecond|\bms\b|speculat|both runs|quiet|under load|fastest|both tests|both trials|background|busy run",
            text,
        ):
            self.pending = None
            return "Say a budget in milliseconds, include both runs, exclude speculation, or ask for current settings."
        self.pending = None
        value = budget(text)
        if value is not None:
            if not 100 <= value <= 10000:
                return "Use one whole budget from 100 to 10000 milliseconds."
            self.limit = value
        if "speculat" in text:
            self.allow = not bool(
                re.search(
                    r"no |without|exclude|disable|off|avoid|remove|do not|don't|stop",
                    text,
                )
            )
        if "quiet" in text:
            self.both = False
        elif re.search(r"both|under load|background|busy run", text):
            self.both = True
        best = self.winner()
        if not best:
            nearest = self.winner(10**9)
            return f"No match. The fastest eligible replay exceeded your budget by {nearest['total_ms'] - self.limit} milliseconds."
        self.pending = Choice(best["strategy"], best["speculate"])
        scope = "across both runs" if self.both else "in the quiet run"
        return f"{self.pending.spoken()} took {best['total_ms']} milliseconds {scope}. Say confirm to apply."

    def winner(self, limit=None):
        rows = self.trials[0]
        if self.both:

            def key(r):
                return r["strategy"], r["speculate"]

            other = {key(r): r for r in self.trials[1]}
            rows = [
                max(r, other[key(r)], key=lambda x: x["total_ms"])
                for r in rows
                if key(r) in other
            ]
        candidates = rank(rows, limit or self.limit, self.allow)
        return candidates[0] if candidates else None

    def status(self):
        return dict(
            budget=self.limit,
            both=self.both,
            allow=self.allow,
            revision=self.revision,
            selected=self.current.spoken(),
            proposal=self.pending.spoken() if self.pending else None,
        )
