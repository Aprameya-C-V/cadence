# Recognition-aware DSP selection

14 December 2026 · Apple M4 · 16 GB · CPU inference · generated English speech

## Question

Earlier ablations showed that fixed denoising does not improve recognition on this front end and sometimes hurts it. This pass asks whether a per-utterance selector can get the best of raw and enhanced audio, and whether acoustic features alone are enough to choose or the recognizer has to be in the loop.

## Setup

50 generated booking requests, three noise types (pink, white, hum) and five SNRs (20, 10, 5, 0, -5 dB) give 750 mixtures. Each mixture is streamed through three causal 512-sample front ends: raw (high-pass only), Wiener and spectral subtraction. Every output is decoded by the streaming Zipformer, which also reports mean token log probability. The transcript is parsed with the lexicon-enabled slot parser. "Fields" means one transcript yielded the right destination, weekday and seat count.

Systems compared:

- always raw, always Wiener, always spectral.
- acoustic router: a rule over the raw pass features (median estimated SNR and risk fraction from the front end), thresholds tuned on the first 25 prompts only.
- confidence cascade: decode raw and enhanced, keep the higher mean token log probability.
- slot cascade: keep the transcript with more parsed booking fields, ties broken by confidence. Two-mode (raw, Wiener) and three-mode versions.
- confidence gate: keep raw unless its confidence falls below a threshold, then cascade.
- oracle: hindsight best mode per utterance.

Run: `uv run --no-sync python -m benchmarks.adaptive_dsp` · Per-utterance rows in [adaptive-dsp.json](adaptive-dsp.json) · Corrected WER recomputed by `benchmarks/rescore.py` in [adaptive-dsp-rescored.json](adaptive-dsp-rescored.json).

The word error in this report was recomputed with `cadence/eval.py` after the first version scored number words against digits; field counts are unchanged. The previous values are kept in the rescored JSON as `previous_wer`.

## Results

All 750 mixtures:

| System | WER | Fields correct | Decodes |
|---|---:|---:|---:|
| Always raw | 0.3947 | 422/750 | 1 |
| Always Wiener | 0.3891 | 410/750 | 1 |
| Always spectral | 0.3907 | 407/750 | 1 |
| Acoustic router | 0.3891 | 410/750 | 1 |
| Confidence cascade, raw + Wiener | 0.3846 | 421/750 | 2 |
| Confidence cascade, all three | 0.3842 | 419/750 | 3 |
| Slot cascade, raw + Wiener | 0.3771 | 462/750 | 2 |
| Slot cascade, all three | 0.3766 | 466/750 | 3 |
| Oracle | 0.3577 | 466/750 | 3 |

Held-out half, prompts 25 to 49, never used to tune anything:

| System | WER | Fields correct |
|---|---:|---:|
| Always raw | 0.4118 | 210/375 |
| Always Wiener | 0.4088 | 194/375 |
| Always spectral | 0.4080 | 201/375 |
| Acoustic router | 0.4088 | 194/375 |
| Slot cascade, raw + Wiener | 0.3977 | 225/375 |
| Slot cascade, all three | 0.3958 | 228/375 |
| Oracle | 0.3726 | 228/375 |

Confidence gate: at every threshold tested (-0.5 to 0) the fields score stayed between 418 and 421, no better than always raw. At -0.5 it still decoded enhanced audio for 290 of 750 utterances; below -0.35 it fell back on almost all of them.

## Findings

- Fixed enhancement does not help this engine. Word error is within 0.006 across the three modes (raw 0.3947, Wiener 0.3891, spectral 0.3907) and the field count drops from 422 (raw) to 410 (Wiener) and 407 (spectral).
- The acoustic router cannot choose. The front end reports an estimated SNR of 6.7 to 7.2 dB for pink and white noise at every true SNR from 20 dB down to -5 dB; only hum moves (4.6 dB at 10 dB down to 2.2 dB at -5 dB). The tuned rule therefore degenerates to always Wiener and scores identically. The noise tracker is effectively blind to broadband SNR, so blind routing would need a working estimator first.
- Recognition in the loop does work. Selecting between raw and Wiener by parsed slots then token confidence raises field accuracy from 422 to 462 of 750 (+5.3 points) and to 225 of 375 on the held-out half, within 3 to 4 fields of the oracle. With a third mode it equals the oracle exactly (466 of 750, 228 of 375).
- The gain comes from the slot objective, not from confidence. A confidence-only cascade scores 421 of 750, no better than raw.
- Word error improves less than field accuracy: 0.3947 to 0.3771 for the two-mode slot cascade, against 422 to 462 for fields. The selector is optimising slot recovery, so a WER-only evaluation would rank it a modest gain rather than the large field gain it delivers.
- Cost is two decodes per utterance for the raw plus Wiener cascade, or three for all modes. Local Zipformer decode is about 0.11 s per clip, so the two-mode cascade is about 0.22 s of CPU before overlap. The gate did not reduce this without losing the gain.

## Limits

- Synthetic fixtures, two Kokoro voices, deterministic noise, one streaming recogniser, no human speech.
- The selector uses the reservation parser as its objective. The gain is specific to slot-filling dialogue with a known grammar; a generic transcription product gets almost nothing from this selector.
- Single sample per condition, no repeated trials or confidence intervals.
- Decision thresholds for the acoustic router and the gate were tuned on half the prompts only. The cascades have no tuned thresholds; they compare per-utterance scores.

## In the runtime

`dsp=cascade` implements the two-mode slot cascade in the streaming path: one recogniser stream per front end, both fed every frame, decision at endpoint by slot count then token confidence with ties to raw, and a `dsp` event carrying the chosen mode, both transcripts, both confidence scores and the decision time. Measured cost is 1.97 times single-front-end recognition per clip (0.126 to 0.249 s p50) and 23 ms for the decision itself. See [Latency](LATENCY.md).

## Recommendation

Keep raw as the default front end. Where a second decode fits the latency budget and the fields matter, use the slot-aware raw plus Wiener cascade; it recovers the oracle on held-out prompts. Do not ship blind acoustic routing on the current SNR estimate.