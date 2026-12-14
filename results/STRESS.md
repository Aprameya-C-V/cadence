# Cadence reservation and acoustic experiments

14 December 2026 · Apple M4 · 16 GB · local CPU inference · generated English speech

## What happened

In the [browser run](browser-reservation.json), typed input requested 15 seats to Delhi on Tuesday. After playback started, the browser interrupted the first readback and submitted Mumbai on Friday. The client acknowledged both phrases for version 2. A confirmation caused one SQLite insert. The sandbox raised a timeout after commit and found the row by idempotency key. The recording uses real response audio at 1.2×.

In the separate [voice replay](voice.json), speech recognition returned “dully” for Delhi and “women by” for Mumbai. The agent asked for the missing city and made no reservation. This run preceded the spelling prompt. Its SDK playback receipts are protocol probes, not speaker measurements.

[400 scripted checks](transactions.json) passed across 50 input combinations and eight control paths. These exercise the deterministic parser and SQLite without recognition. They include early confirmation, interruption, correction, risk flag, backchannel, cancellation, retry and timeout.

## What playback and risk checks changed

[Harness](../benchmarks/matrix.py) · [Totals](matrix.json) · [Per-input results](matrix.jsonl)

50 unique requests × six conditions × three variants gave 900 recognizer runs. The same generated clean clip was repeated three times. Each other condition used pink noise, white noise and hum at a nominal 20, 10, 5, 0 or −5 dB. Signals were clipped to the PCM range. Each recognized request was reused across eight scripted continuations. This gives 7,200 control paths per policy, not 7,200 independent calls. The third policy uses frame-level spectral flatness risk aggregated over detected speech. All policies use the same recognizer outputs. No external provider or public leaderboard is represented.

| Policy | Unauthorized writes / 4,500 | Wrong details / 2,700 | Correct / 2,700 | Unresolved / 2,700 |
|---|---:|---:|---:|---:|
| Assume readback played | 784 | 3 | 183 | 2,514 |
| Require receipt | 0 | 3 | 183 | 2,514 |
| Receipt and acoustic gate | 0 | 0 | 171 | 2,529 |

The permissive control explicitly marks generated readbacks as played. Its 784 violations reflect that design, not a measured failure rate for a third-party framework. Unauthorized cases expect no write after an interruption, missing receipt, correction without a fresh receipt, backchannel or cancellation. Authorized cases expect one correct write after normal confirmation, duplicate confirmation or post-commit timeout. A held case can also be a recognition failure, so the authorized completion rate is essential. The full policy completed only 6.3% on the first attempt. The largest obstacle was recognizing city names with this English speech model.

## Clarifying an unrecognized city

[Paired repair data](paired-repair.json) · [Code](../benchmarks/repair.py)

501 of the 900 first turns had a parsed weekday and count, no city and no acoustic hold. The harness supplied the intended city as a newly synthesized, clean phonetic code. It reused 12 recorded recognition outputs across six cities and two voices. Both arms received the same recognized code. The simple control explicitly disables the extra challenge and sends a scripted confirm. The challenge arm recognizes generated clean “Confirm [number] [weekday]” clips reused across requests. Both receive scripted playback receipts.

| Policy | Correct | Wrong details | Unresolved |
|---|---:|---:|---:|
| Generic confirm | 341 | 18 | 142 |
| Repeat count and weekday | 303 | 0 | 198 |

The stronger check held 56 additional cases, including 38 that would have completed correctly. These are exploratory observations on shared synthetic fixtures. Confirmation modalities differ, so the difference cannot be attributed solely to the policy. Zero observed errors does not establish general safety. Earlier exploratory runs in repair.json and challenge.json used separately generated code transcripts. Only paired-repair.json uses matched inputs. Test on held-out speakers and real rooms before drawing conclusions.

## DSP

[Acoustic suite](dsp.json) · [Initial echo setup](dsp-initial.json) · [Recognition ablation](recognition.json)

- The far-end-only synthetic two-tap echo test measured 13.57 dB ERLE for LMS and 20.87 dB for NLMS. During overlapping speech, near-end SI-SDR was 13.18 and 17.44 dB respectively. The initial NLMS version reached 26.73 dB ERLE but degraded near-end speech to −5.95 dB SI-SDR. Freezing adaptation on excess residual energy improved double-talk preservation on the same development fixture. The offline reference has a known 3 ms delay. This does not test live speaker-to-mic echo.
- A 60-row noise sweep used one synthetic question with white, pink, fan and transient noise. Median SI-SDR change versus each unfiltered mixture was −1.89 dB for high-pass only, −1.52 dB for Wiener and −1.46 dB for spectral subtraction. The two STFT methods were aligned for their 16 ms overlap-add delay. High-pass phase distortion can affect SI-SDR.
- In 108 recognition runs on six generated phrases, aggregate word error over the noisy pink-noise subset was 43.8% for high-pass only, 48.6% for Wiener and 49.5% for spectral subtraction. The internal raw label means high-pass only. Additional denoising stays optional. There is no demonstrated overall recognition improvement.

These results cover local fixtures. Public benchmark scores, language switching, measured human comprehension, real telephone audio and robust open-domain authorization remain unverified. The next study should vary human speakers, independently randomize confirmation and noise, and report uncertainty by speaker and task.
