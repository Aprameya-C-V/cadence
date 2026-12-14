# Cross-engine recognition comparison

14 December 2026 · Apple M4 · 16 GB · CPU inference · generated English speech

## Setup

The 50 generated booking requests from `benchmarks/corpus.py` are transcribed by five engines. Each clip is used twice, once clean and once mixed with pink noise at 10 dB, so every engine sees identical PCM. All scoring uses `cadence.booking.parse_details`, once with the alias tables only and once with the phonetic lexicon, so the parser is held constant across engines. Word error is computed over "book N seats to CITY on DAY". Seconds are wall time for one whole clip: local inference for the two local engines, network round trip for the API engine.

Two Gemini families are measured. The non-live arm calls `generateContent` with a fixed transcription prompt. The live arm opens a Live API session on `gemini-4-live` and `gemini-3.8-live`, streams each clip as 16 kHz PCM, and reads the input transcription while ignoring the spoken reply. Two corrections to earlier notes: the SDK model list is paginated (70 models, the first page shows 29), and the Live endpoint on this key accepts only `api_version="v1alpha"`; v1beta returns 404 for every Live model name. The runtime native path now uses v1alpha.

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
| gemini-4-live, Live API | clean | 0.371 | 46/50 | 50/50 | 50/50 | 50/50 | 50/50 | 12.881 |
| gemini-4-live, Live API | pink 10 dB | 0.386 | 45/50 | 49/50 | 49/50 | 49/50 | 49/50 | 12.660 |
| gemini-3.8-live, Live API | clean | 0.386 | 45/50 | 49/50 | 49/50 | 49/50 | 49/50 | 9.761 |
| gemini-3.8-live, Live API | pink 10 dB | 0.371 | 47/50 | 50/50 | 50/50 | 50/50 | 50/50 | 10.039 |

"All three" means the same transcript yielded the right destination, weekday and seat count. Per-clip rows are in [engines.json](engines.json). A second run of the two local engines reproduced every accuracy count exactly; the median second per clip moved by about 2% with machine load. Each live model lost one clip to a provider error, a quota rejection on gemini-4-live pink noise and a 30 s turn timeout on gemini-3.8-live clean audio, both counted as incorrect. For the live rows the median is socket open to end of turn: connection setup is 0.56 s and the model turn is 9.0 to 12.1 s, because the Live model also speaks a reply that the transcription prompt asked it to give.

## What the numbers say

- Word error ranks engines differently from field accuracy. Whisper small and Gemini are tied at 0.371 on clean audio, while Gemini writes 45 of 50 destinations correctly unaided and Whisper 34. A deployment cares about the fields, so report both.
- The lexicon closes the destination gap for every engine rather than only for the streaming one: Whisper goes 34 to 50 clean and 29 to 50 noisy, Gemini 45 to 50, Zipformer 4 to 45. Whisper still misspells 16 of 50 clean city names ("Puna", "Deli", "go", "Chen'ai", "Hyderabot").
- Pink noise at 10 dB raises the streaming transducer's word error from 0.497 to 0.551, and its field accuracy moves by one or two clips in either direction, which is inside what 50 samples can show. Neither batch engine moves at this level. So this pass gives no evidence that noise at 10 dB is what limits recognition here, and the earlier DSP ablations that showed enhancement hurting word error still stand for that front end.
- Zipformer is nine times faster than Whisper small and thirty-four times faster than the API engine, and it is the only engine here that streams. Its 76% clean and 78% noisy three-field rate is the ceiling the dialogue layer can reach with local CPU inference today.
- Whisper small int8 is batch only: 1.0 s for a three to four second clip on this CPU, spent after endpointing. A streaming deployment would have to buffer the utterance first.
- The two Live models match the batch engines on fields (49 to 50 of 50 with the lexicon) and need the lexicon least (45 to 47 of 50 destinations written correctly unaided). They are 80 to 115 times slower per clip than the local streaming transducer. The latency includes spoken output that a pure transcription request does not need, so this is the cost of the provider-managed voice path, not the floor for Live transcription.
- The free-tier quota was exhausted by the live runs. A later probe of non-live `gemini-3.8-flash` returned 503 and `gemini-4-neon` returned 429, so the newer non-live flash family has no row yet. The runtime defaults already point at gemini-3.8-flash for flash mode and gemini-4-live for native mode.

## Limits

- 50 synthetic prompts, two Kokoro voices, one noise type at one SNR, one sample per condition. No repeated trials, no confidence intervals.
- Whisper small int8 only. Medium and large, and Whisper with an `initial_prompt` bias toward the city list, are untested and the last one is the obvious next check because it is the batch equivalent of the lexicon.
- The API engine was throttled during the run. Wall time per clip varied from 2.5 s to 7 s with occasional retries, so treat its latency column as an order of magnitude, not a service level.
- No human speaker, no Indian English accent test, no code switching, no telephone audio, no real room noise. The generated fixtures are the main reason these numbers cannot be quoted as field performance.

## Reproduce

```sh
uv run --no-sync --with faster-whisper python -m benchmarks.engines
uv run --no-sync python -m benchmarks.engines --only gemini-3.1-flash-lite
uv run --no-sync python -m benchmarks.live_engines
```

Each command merges into `results/engines.json` and replaces only its own engine rows. The live run takes about 20 minutes at concurrency 6 because each turn is 9 to 12 s.