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
- In 108 recognition runs on six generated phrases, aggregate word error over the noisy pink-noise subset was 43.8% for high-pass only, 48.6% for Wiener and 49.5% for spectral subtraction. The internal raw label means high-pass only. Additional denoising stays optional. There is no demonstrated overall recognition improvement. These three figures were recomputed with `cadence/eval.py` after the engine comparison exposed a number-formatting error in that harness; the DSP values are unchanged because both sides of that comparison came from the same spoken text. Rescored output is in `recognition-rescored.json`.

## Closed-vocabulary destination matching

[Matcher](../cadence/lexicon.py) · [Benchmark arm](../benchmarks/matrix.py) · [Totals](matrix.json) · [Per-input results](matrix.jsonl)

The recognizer writes city names as unrelated English words on clean audio: "delly", "chinai", "poona", "hyder about", "go". Recomputing the matrix rows by condition gave 12 of 150 clean transcripts containing a literal city name, against 15 of 250 with pink noise. Noise therefore moves that count by a few rows while denoising measurably worsens word error, so the blocking failure is domain vocabulary rather than signal quality.

`cadence/lexicon.py` encodes the destination slot of an utterance to a coarse phonetic key, compares it with the twelve destination names, and accepts a match only when the best key is close, clear of the runner-up and of comparable length. Otherwise it returns nothing and the dialogue asks for the city. Both arms below replay the same 900 recognized transcripts through the same eight scripted continuations, so the comparison is paired per transcript and no ASR was re-run between arms.

| Arm | Correct first attempt / 900 | Unresolved / 900 | Wrong details / 900 |
|---|---:|---:|---:|
| Receipt and acoustic gate | 57 (6.3%) | 843 | 0 |
| Receipt and acoustic gate, with lexicon | 463 (51.4%) | 435 | 2 (0.2%) |

Clean audio only:

| Arm | Correct first attempt / 150 | Unresolved / 150 |
|---|---:|---:|
| Receipt and acoustic gate | 12 (8.0%) | 138 |
| Receipt and acoustic gate, with lexicon | 111 (74.0%) | 39 |

Per destination on clean audio:

| Destination | Without lexicon | With lexicon |
|---|---:|---:|
| Delhi | 6/27 | 27/27 |
| Hyderabad | 0/24 | 24/24 |
| Goa | 6/24 | 21/24 |
| Chennai | 0/24 | 15/24 |
| Pune | 0/24 | 15/24 |
| Mumbai | 0/27 | 9/27 |

Across all eight scripted scenarios and six conditions:

| Arm | Unauthorized writes / 4,500 | Wrong details / 7,200 | Correct completions / 7,200 |
|---|---:|---:|---:|
| Assume readback played | 784 | 3 | 183 |
| Assume readback played, with lexicon | 1,730 | 9 | 1,596 |
| Require receipt | 0 | 3 | 183 |
| Require receipt, with lexicon | 0 | 9 | 1,596 |
| Receipt and acoustic gate | 0 | 0 | 171 |
| Receipt and acoustic gate, with lexicon | 0 | 6 | 1,389 |

The permissive control writes more when more authorized bookings complete, so its unauthorized count rises with the lexicon arm. The receipt gate holds at zero in both arms.

Matcher behaviour over the 900 transcripts: 623 matched the intended destination, 276 returned nothing and 1 matched a different city. The single wrong match came from a pink-noise transcript, "fifteen seeks to queen on thursday", which returned Chennai. Mumbai is often heard as "one buy" or "mind buy" and is deliberately left unmatched rather than guessed, so the phonetic-code challenge remains its path. Matching never bypasses the readback, acknowledgement or confirm requirements; a wrong match is spoken back before any commit and the caller can correct it.

Limits: one synthetic fixture set, twelve destinations, English only, thresholds chosen on these fixtures, two Kokoro voices, no human speakers and no held-out corpus. The 0.2% wrong-slot rate is a measured count on this fixture set, not a general safety claim. The same matrix should be re-run on human speech before the number is quoted anywhere else.

## Restatement gate for phonetic destinations

[Failure traces](FAILURES.md) · [Totals](matrix.json)

The six incorrect outcomes in the lexicon arm came from two first turns: one phantom destination ("queen" collapsing onto the Chennai key) and one corrupted seat count ("two seats" heard as "fifteen"). Both were replayed through three authorised continuations, so two bad drafts produced six runs.

`Booking(echo=True)` now refuses to treat a phonetic destination as authoritative until the caller restates the city and the seat count. A different city or count is applied as a correction, so the draft version bumps and the acknowledgement resets. Exact aliases skip the gate.

| Arm | Unauthorised writes / 4,500 | Wrong details / 7,200 | Correct completions / 7,200 |
|---|---:|---:|---:|
| Receipt and acoustic gate | 0 | 0 | 171 |
| Receipt and acoustic gate, lexicon | 0 | 6 | 1,389 |
| Receipt and acoustic gate, lexicon, echo gate, caller restates | 0 | 0 | 1,389 |
| Receipt and acoustic gate, lexicon, echo gate, caller says "confirm" | 0 | 0 | 171 |

An attentive caller keeps all correct completions and turns the wrong ones into unresolved requests. An inattentive caller cannot authorise a phonetic draft at all. This is a tradeoff between wrong actions and failed ones, not a free win, and the real caller participation rate is unmeasured.

These results cover local fixtures. Public benchmark scores, language switching, measured human comprehension, real telephone audio and robust open-domain authorization remain unverified. The next study should vary human speakers, independently randomize confirmation and noise, and report uncertainty by speaker and task.
