# Cross-engine recognition comparison

14 December 2026 · Apple M4 · 16 GB · CPU inference · generated English speech

## Setup

The 50 generated booking requests from `benchmarks/corpus.py` are transcribed by three engines. Each clip is used twice, once clean and once mixed with pink noise at 10 dB, so every engine sees identical PCM. All scoring uses `cadence.booking.parse_details`, once with the alias tables only and once with the phonetic lexicon, so the parser is held constant across engines. Word error is computed over "book N seats to CITY on DAY". Seconds are wall time for one whole clip: local inference for the two local engines, network round trip for the API engine.

The Gemini Live API is not available on this key. `gemini-3.1-flash-live-preview`, `gemini-2.5-flash-live` and `gemini-live-2.5-flash-preview` all return HTTP 404 on the WebSocket handshake, and the model list exposes no model with `bidiGenerateContent`. The API arm therefore uses non-live `generateContent` with a fixed transcription prompt. That measures recognition quality only, not the live path the runtime uses.

Run: `uv run --no-sync --with faster-whisper python -m benchmarks.engines`

## Results

| Engine | Audio | WER | Destination, aliases | Destination, lexicon | Weekday | Count | All three | Median s/clip |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Zipformer streaming, greedy | clean | 0.497 | 4/50 | 45/50 | 50/50 | 41/50 | 38/50 | 0.112 |
| Zipformer streaming, greedy | pink 10 dB | 0.551 | 6/50 | 44/50 | 50/50 | 44/50 | 39/50 | 0.112 |
| faster-whisper small, int8 | clean | 0.371 | 34/50 | 50/50 | 50/50 | 50/50 | 50/50 | 0.986 |
| faster-whisper small, int8 | pink 10 dB | 0.369 | 29/50 | 50/50 | 50/50 | 50/50 | 50/50 | 0.985 |
| gemini-3.1-flash-lite, non-live | clean | 0.371 | 45/50 | 50/50 | 50/50 | 50/50 | 50/50 | 3.934 |
| gemini-3.1-flash-lite, non-live | pink 10 dB | 0.386 | 39/50 | 50/50 | 50/50 | 50/50 | 50/50 | 3.808 |

"All three" means the same transcript yielded the right destination, weekday and seat count. Per-clip rows are in [engines.json](engines.json). A second run of the two local engines reproduced every accuracy count exactly; the median second per clip moved by about 2% with machine load.

## What the numbers say

- Word error ranks engines differently from field accuracy. Whisper small and Gemini are tied at 0.371 on clean audio, while Gemini writes 45 of 50 destinations correctly unaided and Whisper 34. A deployment cares about the fields, so report both.
- The lexicon closes the destination gap for every engine rather than only for the streaming one: Whisper goes 34 to 50 clean and 29 to 50 noisy, Gemini 45 to 50, Zipformer 4 to 45. Whisper still misspells 16 of 50 clean city names ("Puna", "Deli", "go", "Chen'ai", "Hyderabot").
- Pink noise at 10 dB raises the streaming transducer's word error from 0.497 to 0.551, and its field accuracy moves by one or two clips in either direction, which is inside what 50 samples can show. Neither batch engine moves at this level. So this pass gives no evidence that noise at 10 dB is what limits recognition here, and the earlier DSP ablations that showed enhancement hurting word error still stand for that front end.
- Zipformer is nine times faster than Whisper small and thirty-four times faster than the API engine, and it is the only engine here that streams. Its 76% clean and 78% noisy three-field rate is the ceiling the dialogue layer can reach with local CPU inference today.
- Whisper small int8 is batch only: 1.0 s for a three to four second clip on this CPU, spent after endpointing. A streaming deployment would have to buffer the utterance first.

## Limits

- 50 synthetic prompts, two Kokoro voices, one noise type at one SNR, one sample per condition. No repeated trials, no confidence intervals.
- Whisper small int8 only. Medium and large, and Whisper with an `initial_prompt` bias toward the city list, are untested and the last one is the obvious next check because it is the batch equivalent of the lexicon.
- The API engine was throttled during the run. Wall time per clip varied from 2.5 s to 7 s with occasional retries, so treat its latency column as an order of magnitude, not a service level.
- No human speaker, no Indian English accent test, no code switching, no telephone audio, no real room noise. The generated fixtures are the main reason these numbers cannot be quoted as field performance.

## Reproduce

```sh
uv run --no-sync --with faster-whisper python -m benchmarks.engines
uv run --no-sync python -m benchmarks.engines --only gemini-3.1-flash-lite
```

Both commands rewrite `results/engines.json`; the `--only` form replaces just that engine's rows and keeps the others.