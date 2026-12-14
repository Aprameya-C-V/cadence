# Second-opinion verification: is a second recogniser worth it?

14 December 2026 · Apple M4 · 16 GB · CPU inference · local models only

## Question

The streaming recogniser with the phonetic lexicon produced one wrong destination in 900 transcripts, and the restatement gate now removes it for an attentive caller. A second recogniser could remove the dependence on caller attention. This pass measures whether a second opinion actually catches the failures.

## Method

500 of the 900 StressBench mixtures were transcribed with faster-whisper small int8: all 50 clean clips and the 20, 10 and 0 dB conditions for pink, white and hum. Each transcript goes through the same slot parser, so the comparison is destination to destination on identical audio. The 400 -5 and 5 dB rows were not run to keep the batch under twenty minutes.

The first two attempts at this batch stalled twice at zero CPU with a default process pool and four threads per worker. Switching to a spawned pool, one thread per worker and `OMP_NUM_THREADS=1` ran steadily: 500 clips in about sixteen minutes at three workers. The exact cause was not isolated further; thread contention around the model load is the most consistent explanation.

Run: `uv run --no-sync --with faster-whisper python -m benchmarks.verify` · Rows in [verify.json](verify.json).

## Results

| Quantity | Result |
|---|---:|
| Shared rows | 500 |
| Rows where both engines named a destination | 367 |
| Rows where they agreed | 367 |
| Rows where they disagreed | 0 |
| Streaming destinations correct | 379 / 380 |
| Whisper destinations correct | 441 / 442 |
| Streaming correct, whisper silent | 12 |
| Whisper correct, streaming silent | 74 |

The single streaming error is the known phantom: "fifteen seeks to queen on thursday" returned Chennai against Pune. Whisper produced no transcript for that clip at all, only a timestamp-like string, so it offers no correction.

## What an agreement gate would cost

Requiring both recognisers to agree before a destination is used would keep 367 rows (all correct) and discard 13, of which 12 were correct streaming matches. It would catch at most the one wrong row, and only by treating whisper silence as disagreement. Net effect: twelve correct destinations lost to remove one wrong one, before any clarification cost is counted.

A gate that consults whisper only when the streaming side is uncertain cannot be built on this evidence either, because the wrong row looked like every correct one: phonetic score 1.0 and margin 0.33, the same values as "poona", "chinai" and "go" rows that were right.

## Conclusion

For this recogniser pair, on these fixtures, a second opinion is not worth its cost. The evidence supports the restatement gate instead: zero wrong commits with an attentive caller, no correct completions lost, and the only cost is that an inattentive caller cannot authorise a phonetic draft at all.

Whisper remains useful in two places: as a batch recogniser with materially higher destination coverage (441 against 379 of 500), and as a candidate primary engine for offline or non-streaming deployments. It is not a verifier for the streaming model here.

## Limits

- 500 of 900 rows, one noise family at three SNRs, generated speech, two Kokoro voices.
- faster-whisper small int8 only. A larger model might disagree more usefully, and its failure mode on the phantom row might differ.
- The pipeline compares destinations only. Count and weekday disagreements were not measured per engine.
- No human speaker. The phantom row is a synthetic noise artefact, not an observed user request.