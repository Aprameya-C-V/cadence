"""Streaming feature aggregation. No microphone samples are retained."""

from collections import deque
from statistics import median

import numpy as np

from .dsp import Frontend


class Acoustics:
    def __init__(self, mode):
        self.front = Frontend(mode=mode)
        self.frame = 0
        self.reset()

    def reset(self):
        self.features = deque(maxlen=900)
        self.overlap = False

    def process(self, data):
        audio = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768
        clean, metrics = self.front.process(audio)
        self.frame += 1
        return (np.clip(clean, -1, 1) * 32767).astype("<i2").tobytes(), metrics

    @property
    def risk(self):
        if not self.features:
            return True
        return sum(bool(f["risk"]) for f in self.features) / len(self.features) >= 0.4

    def adjustment(self):
        """Extend a rising pitch contour, shorten a confident falling contour."""
        pitches = [
            f["pitch_hz"]
            for f in list(self.features)[-12:]
            if f["pitch_hz"] > 0 and f["harmonicity"] > 0.4
        ]
        if self.risk:
            return 160
        if len(pitches) < 5:
            return 0
        ratio = median(pitches[-2:]) / median(pitches[:3])
        return 128 if ratio > 1.15 else -64 if ratio < 0.85 else 0
