"""Synthetic stress benchmark for Cadence DSP primitives.

Builds controlled noise mixtures from a Kokoro speech fixture and measures
speech enhancement (SI-SDR) and echo cancellation (ERLE) under labelled
synthetic conditions. This is not a field recording; every noise bed and echo
path here is generated.

Run:  uv run --no-sync python -m benchmarks.stress
Output: results/dsp.json
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import wave

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "evidence" / "input.wav"
OUT = ROOT / "results" / "dsp.json"

SR = 16000
FRAME = 512
LEAD_S = 0.3
SNRS = (20.0, 10.0, 5.0, 0.0, -5.0)
MODES = ("raw", "wiener", "spectral")
NOISES = ("white", "pink", "hum", "transient")
LABEL = (
    "synthetic controlled mixtures of a Kokoro speech fixture; not a field recording"
)


def load_wav(path: pathlib.Path, sr: int = SR) -> np.ndarray:
    """Read a mono int16 WAV with stdlib wave and resample with numpy."""
    with wave.open(str(path), "rb") as fh:
        channels = fh.getnchannels()
        width = fh.getsampwidth()
        rate = fh.getframerate()
        raw = fh.readframes(fh.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit PCM, got {8 * width}-bit")
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return resample(data, rate, sr)


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Linear-interpolation resample. Adequate for a fixed 24k -> 16k path."""
    if sr_in == sr_out or len(x) == 0:
        return np.asarray(x, dtype=np.float32)
    n_out = int(round(len(x) * sr_out / sr_in))
    grid = np.arange(n_out, dtype=np.float64) * (sr_in / sr_out)
    return np.interp(grid, np.arange(len(x)), x).astype(np.float32)


def trim_silence(
    x: np.ndarray, rel: float = 0.02, floor_s: float = 0.05, sr: int = SR
) -> np.ndarray:
    """Drop trailing silence only, keeping a short floor."""
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    if peak <= 0.0:
        return x[: max(1, int(floor_s * sr))]
    voiced = np.flatnonzero(np.abs(x) > rel * peak)
    end = int(voiced[-1]) + 1 if len(voiced) else int(floor_s * sr)
    return x[: max(end, int(floor_s * sr))]


def normalize(x: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(x))))
    if rms <= 0.0:
        return np.asarray(x, dtype=np.float32)
    return (x / rms).astype(np.float32)


def white_noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def pink_noise(n: int, seed: int) -> np.ndarray:
    """1/f amplitude shaping in the frequency domain."""
    rng = np.random.default_rng(seed)
    spec = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = np.ones_like(freqs)
    scale[1:] = 1.0 / np.sqrt(freqs[1:])
    return normalize(np.fft.irfft(spec * scale, n=n))


def fan_hum(n: int, seed: int) -> np.ndarray:
    """Tonal fan hum: 120 Hz plus harmonics, slow amplitude modulation."""
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)
    mod = 1.0 + 0.15 * np.sin(2 * np.pi * 3.7 * t + rng.uniform(0, 2 * np.pi))
    hum = np.zeros(n)
    for k, amp in ((1, 1.0), (2, 0.5), (3, 0.3), (4, 0.15)):
        hum += amp * np.sin(2 * np.pi * 120 * k * t)
    return normalize(hum * mod)


def transient_noise(n: int, seed: int, rate_hz: float = 1.5) -> np.ndarray:
    """Seeded decaying bursts of band-limited noise."""
    rng = np.random.default_rng(seed)
    out = np.zeros(n, dtype=np.float64)
    burst = 480
    t = np.arange(burst) / SR
    for start in rng.integers(0, max(1, n - burst), size=max(1, int(rate_hz * n / SR))):
        amp = rng.uniform(0.4, 1.0)
        out[start : start + burst] += (
            amp * rng.standard_normal(burst) * np.exp(-t / 0.04)
        )
    return normalize(out)


def make_noise(kind: str, n: int, seed: int) -> np.ndarray:
    builders = {
        "white": white_noise,
        "pink": pink_noise,
        "hum": fan_hum,
        "transient": transient_noise,
    }
    try:
        return builders[kind](n, seed)
    except KeyError as exc:
        raise ValueError(f"unknown noise kind: {kind}") from exc


def scale_to_snr(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Scale noise to a target SNR against the active (non-silent) speech power."""
    active = clean[np.abs(clean) > 1e-4]
    p_sig = float(np.mean(np.square(active))) if len(active) else 0.0
    p_noise = float(np.mean(np.square(noise)))
    if p_sig <= 0.0 or p_noise <= 0.0:
        return noise.astype(np.float32)
    gain = np.sqrt(p_sig / (p_noise * 10.0 ** (snr_db / 10.0)))
    return (noise * gain).astype(np.float32)


def mixture(
    speech: np.ndarray, kind: str, snr_db: float, seed: int, lead_s: float = LEAD_S
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mixture, clean-with-lead, scaled noise). First lead_s is pure noise."""
    lead = int(lead_s * SR)
    clean = np.concatenate([np.zeros(lead, np.float32), speech.astype(np.float32)])
    noise = scale_to_snr(clean, make_noise(kind, len(clean), seed), snr_db)
    return (clean + noise).astype(np.float32), clean, noise


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    """Scale-invariant SDR in dB. Capped at 100 dB for numerical silence."""
    ref = reference.astype(np.float64)
    est = estimate.astype(np.float64)
    n = min(len(ref), len(est))
    ref, est = ref[:n], est[:n]
    energy = float(np.dot(ref, ref))
    if energy <= 1e-20:
        return 0.0
    target = (np.dot(est, ref) / energy) * ref
    err = est - target
    e_t = float(np.dot(target, target))
    e_e = float(np.dot(err, err))
    if e_t <= 1e-20:
        return -100.0
    if e_e <= 1e-20:
        return 100.0
    return float(min(100.0, 10.0 * np.log10(e_t / e_e)))


def erle_db(mic: np.ndarray, residual: np.ndarray, skip_s: float = 1.5) -> float:
    """Echo return loss enhancement after convergence, in dB."""
    n = min(len(mic), len(residual))
    start = min(int(skip_s * SR), max(0, n - 1))
    p_mic = float(np.mean(np.square(mic[start:n], dtype=np.float64)))
    p_res = float(np.mean(np.square(residual[start:n], dtype=np.float64)))
    if p_mic <= 1e-20 or p_res <= 1e-20:
        return 0.0
    return float(10.0 * np.log10(p_mic / p_res))


def echo_path(reference: np.ndarray, delay: int = 48, gain: float = 0.6) -> np.ndarray:
    """Single-tap delayed echo with a smaller reflected tap."""
    out = np.zeros_like(reference, dtype=np.float32)
    if delay < len(reference):
        out[delay:] += gain * reference[:-delay]
    second = int(delay * 1.7)
    if second < len(reference):
        out[second:] += 0.25 * gain * reference[:-second]
    return out


def run_frontend(mode: str, signal: np.ndarray) -> tuple[np.ndarray, float]:
    """Stream signal through cadence.dsp.Frontend in 512-sample frames."""
    from cadence.dsp import Frontend

    frontend = Frontend(mode=mode)
    out = np.zeros(len(signal), dtype=np.float32)
    started = time.perf_counter()
    for start in range(0, len(signal), FRAME):
        frame = signal[start : start + FRAME]
        if len(frame) < FRAME:
            frame = np.pad(frame, (0, FRAME - len(frame)))
        result = frontend.process(frame.astype(np.float32))
        audio = result[0] if isinstance(result, tuple) else result
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        out[start : start + len(audio)] = audio[: len(out) - start]
    elapsed = time.perf_counter() - started
    return out, elapsed


def frontend_suite(speech: np.ndarray) -> list[dict]:
    rows = []
    for kind in NOISES:
        for snr_db in SNRS:
            mix, clean, _ = mixture(speech, kind, snr_db, seed=1000 + int(snr_db))
            base = si_sdr(mix, clean)
            for mode in MODES:
                out, elapsed = run_frontend(mode, mix)
                # Align the 256-sample overlap-add delay before scoring.
                if mode != "raw":
                    out = np.pad(out[256:], (0, 256))
                rows.append(
                    {
                        "condition": f"synthetic/{kind}/{snr_db:+.0f}dB",
                        "mode": mode,
                        "snr_db": snr_db,
                        "si_sdr_in_db": round(base, 3),
                        "si_sdr_out_db": round(si_sdr(out, clean), 3),
                        "improvement_db": round(si_sdr(out, clean) - base, 3),
                        "realtime_factor": round(elapsed / (len(mix) / SR), 5),
                    }
                )
    return rows


def echo_suite(speech: np.ndarray, seconds: float = 6.0) -> list[dict]:
    ref = np.resize(speech, int(seconds * SR)).astype(np.float32)
    echo = echo_path(ref)
    mic = (ref * 0.05 + echo + 0.001 * white_noise(len(ref), 7)).astype(np.float32)
    other = load_wav(ROOT / "evidence/travel/0.wav")
    near = scale_to_snr(echo[3 * SR :], np.resize(other, len(ref) - 3 * SR), 0.0)
    dt_mic = mic.copy()
    dt_mic[int(3.0 * SR) :] += near

    rows = []
    for method in ("lms", "nlms"):
        from cadence.dsp import EchoCanceller  # lazy

        def cancel(signal, method=method):
            engine = EchoCanceller(method=method, taps=128)
            return np.concatenate(
                [
                    engine.process(signal[j : j + FRAME], ref[j : j + FRAME])
                    for j in range(0, len(ref), FRAME)
                ]
            )

        residual = cancel(mic)
        dt_residual = cancel(dt_mic)
        rows.append(
            {
                "method": method,
                "taps": 128,
                "delay_ms": round(48 / SR * 1000, 2),
                "erle_db": round(erle_db(mic, residual), 2),
                "double_talk_near_end_si_sdr_db": round(
                    si_sdr(dt_residual[int(3.0 * SR) :], near), 2
                ),
                "note": "ERLE measured far-end only after 1.5 s; near-end SI-SDR during synthetic double-talk",
            }
        )
    return rows


def main() -> int:
    speech = trim_silence(load_wav(FIXTURE))
    if len(speech) < SR:
        print("fixture too short after trimming", file=sys.stderr)
        return 1
    try:
        frontend = frontend_suite(speech)
        echo = echo_suite(speech)
    except ModuleNotFoundError:
        print(
            "cadence.dsp is not available yet; cannot run the benchmark",
            file=sys.stderr,
        )
        return 2

    payload = {
        "label": LABEL,
        "fixture": str(FIXTURE.relative_to(ROOT)),
        "speech_seconds": round(len(speech) / SR, 2),
        "sample_rate": SR,
        "frame": FRAME,
        "lead_noise_ms": int(LEAD_S * 1000),
        "snr_grid_db": list(SNRS),
        "noises": list(NOISES),
        "frontend": frontend,
        "echo": echo,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    best: dict[str, float] = {}
    for row in frontend:
        best[row["mode"]] = max(best.get(row["mode"], -999.0), row["improvement_db"])
    print(f"wrote {OUT.relative_to(ROOT)} ({len(frontend)} frontend rows)")
    print("peak SI-SDR improvement:", best)
    for row in echo:
        print(
            f"{row['method']}: ERLE {row['erle_db']} dB, "
            f"double-talk near-end SI-SDR {row['double_talk_near_end_si_sdr_db']} dB"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
