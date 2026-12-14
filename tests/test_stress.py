"""Tests for the independent helpers in benchmarks.stress."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.stress import (
    FIXTURE,
    SR,
    echo_path,
    erle_db,
    fan_hum,
    load_wav,
    make_noise,
    mixture,
    pink_noise,
    resample,
    scale_to_snr,
    si_sdr,
    transient_noise,
    trim_silence,
    white_noise,
)


@pytest.fixture(scope="module")
def tone() -> np.ndarray:
    t = np.arange(SR, dtype=np.float32) / SR
    return np.sin(2 * np.pi * 440 * t).astype(np.float32)


@pytest.mark.skipif(
    not FIXTURE.exists(), reason="Requires the optional generated speech fixture"
)
def test_load_wav_is_mono_float_16k() -> None:
    audio = load_wav(FIXTURE)
    assert audio.ndim == 1
    assert audio.dtype == np.float32
    assert np.max(np.abs(audio)) <= 1.0
    assert len(audio) / SR > 5.0


def test_resample_preserves_duration_and_tone(tone: np.ndarray) -> None:
    up = resample(tone, SR, 24000)
    assert abs(len(up) - int(SR * 1.5)) <= 1
    back = resample(up, 24000, SR)
    assert abs(len(back) - len(tone)) <= 1
    assert si_sdr(back[: SR // 2], tone[: SR // 2]) > 20.0


def test_trim_silence_drops_trailing_pad(tone: np.ndarray) -> None:
    padded = np.concatenate([np.zeros(800, np.float32), tone, np.zeros(SR, np.float32)])
    trimmed = trim_silence(padded)
    assert len(trimmed) < len(padded) - SR // 2
    assert len(trimmed) > len(tone) // 2


def test_noise_builders_are_seeded_and_finite() -> None:
    for builder in (white_noise, pink_noise, fan_hum, transient_noise):
        a = builder(4096, 11)
        b = builder(4096, 11)
        assert a.shape == (4096,)
        assert np.all(np.isfinite(a))
        assert np.array_equal(a, b)
    assert not np.array_equal(white_noise(4096, 11), white_noise(4096, 12))


def test_pink_noise_favours_low_frequencies() -> None:
    spec = np.abs(np.fft.rfft(pink_noise(1 << 15, 5)))
    low = spec[1:20].mean()
    high = spec[-20:].mean()
    assert low > 5 * high


def test_make_noise_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError):
        make_noise("cuckoo", 128, 1)


def test_scale_to_snr_hits_target(tone: np.ndarray) -> None:
    clean = np.zeros(len(tone), np.float32)
    clean[1000:] = tone[:-1000]
    for snr in (20.0, 0.0, -5.0):
        noise = scale_to_snr(clean, white_noise(len(clean), 3), snr)
        active = clean[np.abs(clean) > 1e-4]
        ratio = np.mean(active**2) / np.mean(noise**2)
        assert 10 * np.log10(ratio) == pytest.approx(snr, abs=0.1)


def test_mixture_leads_with_pure_noise(tone: np.ndarray) -> None:
    mix, clean, noise = mixture(tone, "white", 10.0, seed=4)
    lead = int(0.3 * SR)
    assert np.all(clean[:lead] == 0.0)
    assert np.allclose(mix[:lead], noise[:lead], atol=1e-7)
    assert np.max(np.abs(mix[lead:])) > 0.0


def test_si_sdr_is_scale_invariant_and_bounded() -> None:
    rng = np.random.default_rng(0)
    ref = rng.standard_normal(4096).astype(np.float32)
    assert si_sdr(ref, ref) == 100.0
    assert abs(si_sdr(3.0 * ref, ref) - 100.0) < 1e-6
    noisy = ref + 0.5 * rng.standard_normal(4096).astype(np.float32)
    assert si_sdr(0.2 * noisy, ref) - si_sdr(noisy, ref) == pytest.approx(0.0, abs=1e-3)
    assert si_sdr(noisy, ref) < si_sdr(ref, ref)


def test_echo_path_delays_and_attenuates(tone: np.ndarray) -> None:
    echo = echo_path(tone, delay=48, gain=0.5)
    assert len(echo) == len(tone)
    assert np.all(echo[:48] == 0.0)
    assert echo[48] == pytest.approx(0.5 * tone[0], abs=1e-6)
    assert np.max(np.abs(echo)) < np.max(np.abs(tone))


def test_erle_rewards_a_good_canceller(tone: np.ndarray) -> None:
    echo = echo_path(tone, delay=48, gain=0.5)
    mic = (echo + 0.001 * white_noise(len(tone), 2)).astype(np.float32)
    residual = (mic - echo).astype(np.float32)
    assert erle_db(mic, residual) > 30.0
    assert erle_db(mic, mic) == pytest.approx(0.0, abs=1e-6)
