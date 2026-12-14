"""Causal mono 16 kHz DSP front end and acoustic echo cancellation.

NumPy only. Every processor keeps real, causal state across calls: the high
pass biquad delay line, the overlap-add synthesis tails, the per-bin noise
floor, the previous magnitude spectrum and the echo canceller filter taps.
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000
FRAME_SIZE = 512
HOP = FRAME_SIZE // 2
N_BINS = FRAME_SIZE // 2 + 1

MODES = ("wiener", "spectral", "raw")
METHODS = ("lms", "nlms")

_EPS = 1e-10


def _signal(value: object, name: str) -> np.ndarray:
    """Return a finite 1-D float64 copy of *value*."""
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite samples")
    return array.astype(np.float64, copy=True)


class _HighPass:
    """Second order Butterworth high pass (RBJ biquad) with delay state."""

    def __init__(self, cutoff_hz: float = 80.0, sample_rate: int = SAMPLE_RATE) -> None:
        w0 = 2.0 * np.pi * cutoff_hz / sample_rate
        alpha = np.sin(w0) / (2.0 * np.sqrt(0.5))
        cos_w0 = np.cos(w0)
        a0 = 1.0 + alpha
        self._b = (
            np.array([(1.0 + cos_w0) / 2.0, -(1.0 + cos_w0), (1.0 + cos_w0) / 2.0]) / a0
        )
        self._a = np.array([1.0, -2.0 * cos_w0 / a0, (1.0 - alpha) / a0])
        self._x = np.zeros(2)
        self._y = np.zeros(2)

    def process(self, x: np.ndarray) -> np.ndarray:
        b, a = self._b, self._a
        b0, b1, b2 = b
        _, a1, a2 = a
        x1, x2 = self._x
        y1, y2 = self._y
        out = np.empty_like(x)
        for i, sample in enumerate(x):
            y = b0 * sample + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
            out[i] = y
            x2, x1 = x1, sample
            y2, y1 = y1, y
        self._x = np.array([x1, x2])
        self._y = np.array([y1, y2])
        return out


class Frontend:
    """16 kHz, 512 sample front end with denoising and speech metrics."""

    def __init__(self, mode: str = "wiener", sample_rate: int = SAMPLE_RATE) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.sample_rate = int(sample_rate)
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

        self._high_pass = _HighPass(sample_rate=self.sample_rate)
        self._window = 0.5 - 0.5 * np.cos(
            2.0 * np.pi * np.arange(FRAME_SIZE) / FRAME_SIZE
        )
        self._window_sq = self._window**2
        self._analysis_tail = np.zeros(HOP)
        self._ola = np.zeros(HOP)
        self._ola_norm = self._window_sq[HOP:].copy()
        self._noise = None
        self._prev_mag = None
        self._gain = np.ones(N_BINS)

    # -- public API -----------------------------------------------------
    def process(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """Filter one 512 sample frame and return (output, metrics)."""
        x = _signal(frame, "frame")
        if x.size != FRAME_SIZE:
            raise ValueError(f"frame must have {FRAME_SIZE} samples, got {x.size}")

        filtered = self._high_pass.process(x)
        out = filtered.copy()
        for start in range(0, FRAME_SIZE, HOP):
            segment = filtered[start : start + HOP]
            spectrum = np.fft.rfft(
                np.concatenate((self._analysis_tail, segment)) * self._window
            )
            power = spectrum.real**2 + spectrum.imag**2
            self._track_noise(power)
            if self.mode != "raw":
                out = self._reconstruct(spectrum, power, out, start)
            self._analysis_tail = segment.copy()

        enhanced = (out if self.mode != "raw" else filtered).astype(np.float32)
        metrics = self._metrics(filtered, power)
        return enhanced, metrics

    # -- internals ------------------------------------------------------
    def _track_noise(self, power: np.ndarray) -> None:
        if self._noise is None:
            self._noise = power.copy()
            return
        ratio = power / (self._noise + _EPS)
        alpha = np.where(ratio < 2.0, 0.30, 0.002)
        self._noise = (1.0 - alpha) * self._noise + alpha * power

    def _reconstruct(
        self, spectrum: np.ndarray, power: np.ndarray, out: np.ndarray, start: int
    ) -> np.ndarray:
        noise = self._noise
        if self.mode == "wiener":
            gain = 1.0 - 1.5 * noise / (power + _EPS)
        else:
            gain = np.sqrt(np.maximum(1.0 - 1.5 * noise / (power + _EPS), 0.0))
        gain = np.clip(gain, 0.05, 1.0)
        kernel = np.ones(3) / 3.0
        gain = np.convolve(gain, kernel, mode="same")
        self._gain = 0.6 * self._gain + 0.4 * gain

        enhanced = np.fft.irfft(spectrum * self._gain, n=FRAME_SIZE)
        weighted = enhanced * self._window
        chunk = self._ola + weighted[:HOP]
        norm = self._ola_norm + self._window_sq[:HOP]
        out[start : start + HOP] = chunk / np.maximum(norm, 1e-8)
        self._ola = weighted[HOP:]
        self._ola_norm = self._window_sq[HOP:]
        return out

    def _pitch(self, x: np.ndarray) -> tuple[float, float]:
        centered = x - float(np.mean(x))
        energy = float(np.dot(centered, centered))
        if energy <= 1e-8:
            return 0.0, 0.0
        min_lag = max(2, self.sample_rate // 400)
        max_lag = min(centered.size - 2, self.sample_rate // 60)
        if max_lag <= min_lag:
            return 0.0, 0.0
        autocorr = np.correlate(centered, centered, mode="full")[centered.size - 1 :]
        cumulative = np.concatenate(([0.0], np.cumsum(centered * centered)))
        lags = np.arange(min_lag, max_lag + 1)
        head = cumulative[centered.size - lags]
        tail = cumulative[centered.size] - cumulative[lags]
        r = autocorr[lags] / (np.sqrt(head * tail) + 1e-12)
        best = int(np.argmax(r))
        harmonicity = float(np.clip(r[best], -1.0, 1.0))
        if harmonicity < 0.3:
            return 0.0, harmonicity
        return float(self.sample_rate / lags[best]), harmonicity

    def _metrics(self, filtered: np.ndarray, power: np.ndarray) -> dict:
        rms = float(np.sqrt(np.mean(filtered**2)))
        rms_db = float(20.0 * np.log10(max(rms, 1e-6)))
        zcr = float(np.mean(filtered[1:] * filtered[:-1] < 0.0))

        magnitude = np.sqrt(power)
        if self._prev_mag is None:
            flux = 0.0
        else:
            rise = np.maximum(magnitude - self._prev_mag, 0.0)
            flux = float(np.sum(rise) / (np.sum(magnitude) + 1e-6))
        self._prev_mag = magnitude

        signal_power = float(np.mean(power))
        noise_power = float(np.mean(self._noise)) if self._noise is not None else _EPS
        snr_db = float(
            10.0 * np.log10((signal_power + _EPS) / (max(noise_power, 0.0) + _EPS))
        )
        snr_db = float(np.clip(snr_db, -30.0, 60.0))

        flatness = float(
            np.exp(np.mean(np.log(power + 1e-12))) / (np.mean(power) + 1e-12)
        )
        pitch_hz, harmonicity = self._pitch(filtered)
        risk = bool(rms_db > -55.0 and flatness > 0.35)

        return {
            "snr_db": snr_db,
            "pitch_hz": float(pitch_hz),
            "rms_db": rms_db,
            "harmonicity": float(harmonicity),
            "flux": flux,
            "zcr": zcr,
            "risk": risk,
        }


class EchoCanceller:
    """Causal adaptive echo canceller with double talk protection."""

    def __init__(self, method: str = "nlms", taps: int = 128) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {method!r}")
        if isinstance(taps, bool) or not isinstance(taps, int) or taps < 1:
            raise ValueError(f"taps must be a positive integer, got {taps!r}")
        self.method = method
        self.taps = taps
        self._weights = np.zeros(taps)
        self._history = np.zeros(taps)
        self._baseline = None

    def process(self, mic: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Return the echo residual for one block of mic/reference samples."""
        near = _signal(mic, "mic")
        far = _signal(reference, "reference")
        if near.size != far.size:
            raise ValueError(
                f"mic and reference must have equal length, got {near.size} and {far.size}"
            )

        trial, _, _ = self._run(
            near, far, self._weights.copy(), self._history.copy(), False
        )
        ref_power = float(np.mean(far**2))
        err_power = float(np.mean(trial**2))
        double_talk = (
            self._baseline is not None
            and self._baseline > 1e-9
            and err_power > 4.0 * self._baseline
        )
        # After convergence, do not train the echo path on independent speech.
        # The absolute error floor alone drifts upwards in sustained double talk.
        prediction = float(np.mean((near - trial) ** 2))
        if self.method == "nlms" and np.linalg.norm(self._weights) > 0.25:
            double_talk |= err_power > 0.12 * prediction + 1e-5
        adapt = ref_power > 1e-8 and not double_talk

        residual, history, weights = self._run(
            near, far, self._weights.copy(), self._history.copy(), adapt
        )
        self._weights = weights
        self._history = history
        self._baseline = (
            err_power
            if self._baseline is None
            else 0.9 * self._baseline + 0.1 * err_power
        )
        self._weights = np.clip(self._weights, -4.0, 4.0)
        return residual.astype(np.float32)

    def _run(
        self,
        near: np.ndarray,
        far: np.ndarray,
        weights: np.ndarray,
        history: np.ndarray,
        adapt: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        residual = np.empty_like(near)
        for index in range(near.size):
            history[1:] = history[:-1]
            history[0] = far[index]
            echo = float(weights @ history)
            error = near[index] - echo
            residual[index] = error
            if adapt:
                if self.method == "nlms":
                    energy = float(history @ history) + 0.02
                    weights += (0.18 * error / energy) * history
                else:
                    weights += 0.05 * error * history
        return residual, history, weights
