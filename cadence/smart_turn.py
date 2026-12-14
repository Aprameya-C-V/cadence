"""SmartTurn v3.2 (pipecat-ai, BSD-2) on CPU, with its preprocessing in NumPy.

The model takes the Whisper log-mel spectrogram of the last eight seconds of
audio and returns the probability that the speaker has finished.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

MODEL = Path("models/smart-turn/smart-turn-v3.2-cpu.onnx")
SR = 16000
SAMPLES = 8 * SR
N_FFT, HOP, MELS = 400, 160, 80


def _to_mel(hz):
    """Slaney mel scale: linear below 1 kHz, logarithmic above."""
    hz = np.asarray(hz, dtype=np.float64)
    step = 27.0 / np.log(6.4)
    return np.where(hz < 1000, 3 * hz / 200, 15 + np.log(np.maximum(hz, 1000) / 1000) * step)


def _to_hz(mel):
    step = np.log(6.4) / 27.0
    return np.where(mel < 15, 200 * mel / 3, 1000 * np.exp(step * (mel - 15)))


def _filters() -> np.ndarray:
    bins = np.linspace(0, SR / 2, N_FFT // 2 + 1)
    edges = _to_hz(np.linspace(_to_mel(0), _to_mel(SR / 2), MELS + 2))
    lower = (bins - edges[:-2, None]) / np.diff(edges)[:-1, None]
    upper = (edges[2:, None] - bins) / np.diff(edges)[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    return (weights * (2 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


FILTERS = _filters()
WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Match ``WhisperFeatureExtractor(chunk_length=8)`` with normalisation."""
    x = np.asarray(audio, dtype=np.float32)[-SAMPLES:]
    x = np.pad(x, (SAMPLES - len(x), 0))
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    x = np.pad(x, N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][:-1]
    power = np.abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2
    mel = np.log10(np.maximum(FILTERS @ power.T.astype(np.float32), 1e-10))
    mel = np.maximum(mel, mel.max() - 8)
    return ((mel + 4) / 4).astype(np.float32)


class SmartTurn:
    def __init__(self, path: Path = MODEL, threads: int = 1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def __call__(self, audio: np.ndarray) -> float:
        out = self.session.run(None, {"input_features": log_mel(audio)[None]})
        return float(out[0].reshape(-1)[0])
