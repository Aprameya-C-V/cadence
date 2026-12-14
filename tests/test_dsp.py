"""Tests for cadence.dsp against real synthetic signals."""

from __future__ import annotations

import numpy as np
import pytest

from cadence.dsp import FRAME_SIZE, SAMPLE_RATE, EchoCanceller, Frontend

KEYS = {"snr_db", "pitch_hz", "rms_db", "harmonicity", "flux", "zcr", "risk"}


def tone(
    freq: float, seconds: float, amplitude: float = 0.3, phase: float = 0.0
) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return amplitude * np.sin(2.0 * np.pi * freq * t + phase)


def frames(signal: np.ndarray) -> list[np.ndarray]:
    return [
        signal[i : i + FRAME_SIZE]
        for i in range(0, signal.size - FRAME_SIZE + 1, FRAME_SIZE)
    ]


def rms(signal: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(signal) ** 2)))


def test_rejects_bad_configuration() -> None:
    with pytest.raises(ValueError):
        Frontend(mode="magic")
    with pytest.raises(ValueError):
        Frontend().process(np.zeros(FRAME_SIZE - 1))
    with pytest.raises(ValueError):
        Frontend().process(np.full(FRAME_SIZE, np.nan))


def test_output_contract() -> None:
    rng = np.random.default_rng(0)
    frame = (0.2 * rng.standard_normal(FRAME_SIZE)).astype(np.float32)
    for mode in ("wiener", "spectral", "raw"):
        enhanced, metrics = Frontend(mode=mode).process(frame)
        assert enhanced.dtype == np.float32
        assert enhanced.shape == frame.shape
        assert np.all(np.isfinite(enhanced))
        assert set(metrics) == KEYS
        assert isinstance(metrics["risk"], bool)
        assert all(np.isfinite(metrics[key]) for key in KEYS - {"risk"})
        assert 0.0 <= metrics["harmonicity"] <= 1.0
        assert 0.0 <= metrics["zcr"] <= 1.0


def test_high_pass_removes_dc_and_low_frequency() -> None:
    low = np.concatenate(frames(tone(50.0, 1.0)))
    mid = np.concatenate(frames(tone(1000.0, 1.0)))
    dc = np.full(FRAME_SIZE * 20, 0.8)

    def run(signal: np.ndarray) -> np.ndarray:
        frontend = Frontend(mode="raw")
        return np.concatenate([frontend.process(f)[0] for f in frames(signal)])

    low_out, mid_out, dc_out = run(low), run(mid), run(dc)

    tail = slice(FRAME_SIZE * 10, None)
    assert rms(low_out[tail]) < 0.5 * rms(low[tail])
    assert rms(mid_out[tail]) > 0.8 * rms(mid[tail])
    assert rms(dc_out[tail]) < 0.01


def test_pitch_harmonicity_and_zero_crossings() -> None:
    frontend = Frontend(mode="raw")
    metrics = [frontend.process(frame)[1] for frame in frames(tone(200.0, 0.5))]
    last = metrics[-1]
    assert last["pitch_hz"] == pytest.approx(200.0, rel=0.03)
    assert last["harmonicity"] > 0.85

    sine = Frontend(mode="raw").process(tone(1000.0, 0.1)[:FRAME_SIZE])[1]
    assert sine["zcr"] == pytest.approx(2 * 1000 / SAMPLE_RATE, abs=0.02)

    noise = np.random.default_rng(1).standard_normal(FRAME_SIZE) * 0.1
    noise_frontend = Frontend(mode="raw")
    first = noise_frontend.process(noise)[1]
    second = noise_frontend.process(noise)[1]
    assert first["flux"] == 0.0
    assert second["flux"] > 0.0
    assert second["zcr"] > 0.4
    assert second["harmonicity"] < 0.4


def test_wiener_and_spectral_suppress_steady_noise() -> None:
    noise = 0.03 * np.random.default_rng(2).standard_normal(FRAME_SIZE * 40)
    for mode in ("wiener", "spectral"):
        frontend = Frontend(mode=mode)
        out = np.concatenate([frontend.process(f)[0] for f in frames(noise)])
        assert rms(out[-FRAME_SIZE * 10 :]) < 0.75 * rms(noise[-FRAME_SIZE * 10 :]), (
            mode
        )

    raw = Frontend(mode="raw")
    raw_out = np.concatenate([raw.process(f)[0] for f in frames(noise)])
    assert rms(raw_out[-FRAME_SIZE * 10 :]) > 0.9 * rms(noise[-FRAME_SIZE * 10 :])
    assert rms(raw_out[-FRAME_SIZE * 10 :]) > rms(out[-FRAME_SIZE * 10 :])


def test_snr_and_risk_track_speech_in_noise() -> None:
    rng = np.random.default_rng(3)
    noise = 0.02 * rng.standard_normal(FRAME_SIZE * 40)
    speech = tone(150.0, 40 * FRAME_SIZE / SAMPLE_RATE, amplitude=0.3)
    signal = noise.copy()
    signal[FRAME_SIZE * 25 :] += speech[FRAME_SIZE * 25 :]

    frontend = Frontend()
    metrics = [frontend.process(f)[1] for f in frames(signal)]

    assert metrics[20]["risk"] is True
    assert metrics[-1]["risk"] is False
    assert metrics[-1]["snr_db"] > metrics[20]["snr_db"] + 4.0
    assert metrics[-1]["pitch_hz"] == pytest.approx(150.0, rel=0.05)


def test_frontend_is_deterministic_and_stateful() -> None:
    signal = tone(300.0, FRAME_SIZE * 16 / SAMPLE_RATE) + 0.05 * np.random.default_rng(
        4
    ).standard_normal(FRAME_SIZE * 16)
    first = np.concatenate([Frontend().process(f)[0] for f in frames(signal)])
    second = np.concatenate([Frontend().process(f)[0] for f in frames(signal)])
    assert np.allclose(first, second)

    frontend = Frontend()
    frame = frames(signal)[1]
    first_out = frontend.process(frame)[0]
    second_out = frontend.process(frame)[0]
    assert np.all(np.isfinite(first_out)) and np.all(np.isfinite(second_out))
    assert not np.allclose(first_out, second_out)


def echo_path(reference: np.ndarray) -> np.ndarray:
    echo = np.zeros_like(reference)
    echo[3:] += 0.6 * reference[:-3]
    echo[7:] += 0.3 * reference[:-7]
    return echo


def test_echo_canceller_rejects_bad_configuration() -> None:
    with pytest.raises(ValueError):
        EchoCanceller(method="rls")
    with pytest.raises(ValueError):
        EchoCanceller(taps=0)
    with pytest.raises(ValueError):
        EchoCanceller().process(np.zeros(10), np.zeros(11))


def test_nlms_cancels_echo_and_keeps_state() -> None:
    reference = 0.3 * np.random.default_rng(5).standard_normal(4096)
    mic = echo_path(reference)

    whole = EchoCanceller(method="nlms", taps=64).process(mic, reference)
    split = EchoCanceller(method="nlms", taps=64)
    first = split.process(mic[:2048], reference[:2048])
    second = split.process(mic[2048:], reference[2048:])
    assert np.allclose(whole, np.concatenate([first, second]))
    assert np.all(np.isfinite(whole))
    assert rms(whole[2048:]) < 0.2 * rms(mic[2048:])


def test_lms_stays_bounded() -> None:
    reference = 0.2 * np.random.default_rng(6).standard_normal(2048)
    mic = echo_path(reference)
    residual = EchoCanceller(method="lms", taps=64).process(mic, reference)
    assert residual.shape == mic.shape
    assert np.all(np.isfinite(residual))
    assert rms(residual) < rms(mic)


def test_double_talk_freezes_adaptation() -> None:
    rng = np.random.default_rng(7)
    reference = 0.3 * rng.standard_normal(4096)
    near_end = np.zeros(4096)
    near_end[2048:] = tone(220.0, 2048 / SAMPLE_RATE, amplitude=0.5)
    mic = echo_path(reference) + near_end

    residual = EchoCanceller(method="nlms", taps=64).process(mic, reference)
    tail = residual[3000:]
    assert np.all(np.isfinite(residual))
    assert np.max(np.abs(residual)) < 2.0
    assert float(np.corrcoef(tail, near_end[3000:])[0, 1]) > 0.5
    assert rms(tail) < 1.5 * rms(near_end[3000:])
