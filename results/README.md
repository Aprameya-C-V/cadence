# Local replay, 14 December 2026

Apple M4, 16 GB RAM, Python 3.12.12. The fixture is a single generated English question asking for the capital of Japan. All six configurations used the same audio, Qwen and Kokoro. The second run began after the demo render finished. All six responses named Tokyo.

| Strategy | Speculation | User turn confirmation to first server audio (ms) | Synthesis (ms) |
|---|---|---:|---:|
| Fixed | Off | 1256 | 1159 |
| Fixed | On | 1158 | 1085 |
| VAD | Off | 1084 | 1001 |
| VAD | On | 1107 | 1007 |
| Adaptive | Off | 1081 | 995 |
| Adaptive | On | 1056 | 997 |

Source is replay-quiet.jsonl. Subtract the user event timestamp from the first audio event timestamp. This excludes endpointing delay, network transit, scheduling and audible playback. Each condition ran only once in this pass and the order was fixed. No percentiles, significance or general speedup can be inferred. On this utterance fixed and adaptive selected the same threshold. All three speculative runs discarded an incomplete draft. Two reused the next draft.

The earlier m4-replay.jsonl includes concurrent HyperFrames work. During the last trial the post-confirmation wait rose to 5776 ms. Keep this record separate from the second pass.

barge.jsonl records an SDK test with a second utterance injected after clock audio was sent and before any acknowledgement. Cadence emitted an interrupt with an empty confirmed prefix and produced fresh audio on turn 2. This does not measure acoustic stop time.
