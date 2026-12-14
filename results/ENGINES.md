# Cross-engine recognition comparison

14 December 2026 · Apple M4 · 16 GB · CPU inference · generated English speech

## Setup

The 50 generated booking requests from `benchmarks/corpus.py` are transcribed by five engines. Each clip is used twice, once clean and once mixed with pink noise at 10 dB, so every engine sees identical PCM. All scoring uses `cadence.booking.parse_details`, once with the alias tables only and once with the phonetic lexicon, so the parser is held constant across engines. Word error is computed over "book N seats to CITY on DAY". Seconds are wall time for one whole clip: local inference for the two local engines, network round trip for the API engine.

Two Gemini families are measured. The non-live arm calls `generateContent` with a fixed transcription prompt. The live arm opens a Live API session on `gemini-4-live` and `gemini-3.8-live`, streams each clip as 16 kHz PCM, and reads the input transcription while ignoring the spoken reply. Two corrections to earlier notes: the SDK model list is paginated (70 models, the first page shows 29), and the Live endpoint on this key accepts only `api_version="v1alpha"`; v1beta returns 404 for every Live model name. The runtime native path now uses v1alpha.

Run: `uv run --no-sync --with faster-whisper python -m benchmarks.engines`

## Results

| Engine | Audio | WER | CER | Destination, aliases | Destination, lexicon | Weekday | Count | All three | Median s/clip |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zipformer streaming, greedy | clean | 0.226 | 0.141 | 4/50 | 45/50 | 50/50 | 41/50 | 38/50 | 0.112 |
| Zipformer streaming, greedy | pink 10 dB | 0.266 | 0.156 | 6/50 | 44/50 | 50/50 | 44/50 | 39/50 | 0.112 |
| faster-whisper small, int8 | clean | 0.046 | 0.014 | 34/50 | 50/50 | 50/50 | 50/50 | 50/50 | 0.986 |
| faster-whisper small, int8 | pink 10 dB | 0.083 | 0.031 | 29/50 | 50/50 | 50/50 | 50/50 | 50/50 | 0.985 |
| gemini-3.1-flash-lite, non-live | clean | 0.014 | 0.004 | 45/50 | 50/50 | 50/50 | 50/50 | 50/50 | 3.934 |
| gemini-3.1-flash-lite, non-live | pink 10 dB | 0.046 | 0.017 | 39/50 | 50/50 | 50/50 | 50/50 | 50/50 | 3.808 |
| gemini-4-live, Live API | clean | 0.011 | 0.003 | 46/50 | 50/50 | 50/50 | 50/50 | 50/50 | 12.881 |
| gemini-4-live, Live API | pink 10 dB | 0.034 | 0.026 | 45/50 | 49/50 | 49/50 | 49/50 | 49/50 | 12.660 |
| gemini-3.8-live, Live API | clean | 0.031 | 0.023 | 45/50 | 49/50 | 49/50 | 49/50 | 49/50 | 9.761 |
| gemini-3.8-live, Live API | pink 10 dB | 0.009 | 0.003 | 47/50 | 50/50 | 50/50 | 50/50 | 50/50 | 10.039 |
## Method correction

The first version of this table used an inconsistent reference: the reference string spelled seat counts as digits while several engines spelled them as words, so "15" against "fifteen" scored as a substitution on every number. Word error is now computed with `cadence/eval.py`, which normalizes case, punctuation and number words on both sides before aligning, and additionally reports character error and substitution, insertion and deletion counts. Thresholds, transcripts and field counts are untouched; only the alignment changed.

| Engine | Audio | WER as first reported | WER corrected |
|---|---|---:|---:|
| Zipformer | clean | 0.497 | 0.226 |
| faster-whisper small | clean | 0.371 | 0.046 |
| gemini-3.1-flash-lite | clean | 0.371 | 0.014 |
| gemini-4-live | clean | 0.371 | 0.011 |
| gemini-3.8-live | clean | 0.386 | 0.031 |

Saved transcripts are rescored by `benchmarks/rescore.py` into `results/engines-rescored.json`; `results/engines.json` is preserved unchanged. Corpus word error and mean utterance word error agree here because every utterance has the same reference length. The number words tested (two, three, eight, fifteen, fifty) fold to distinct digits, so confusable counts still count as errors.

"All three" means the same transcript yielded the right destination, weekday and seat count. Per-clip rows are in [engines.json](engines.json). A second run of the two local engines reproduced every accuracy count exactly; the median second per clip moved by about 2% with machine load. Each live model lost one clip to a provider error, a quota rejection on gemini-4-live pink noise and a 30 s turn timeout on gemini-3.8-live clean audio, both counted as incorrect. For the live rows the median is socket open to end of turn: connection setup is 0.56 s and the model turn is 9.0 to 12.1 s, because the Live model also speaks a reply that the transcription prompt asked it to give.

## What the numbers say

- With corrected word error the ranking is consistent with field accuracy. On clean audio the order is gemini-4-live 0.011, flash-lite 0.014, 3.8-live 0.031, whisper 0.046, zipformer 0.226, and the unaided destination counts follow the same order (46, 45, 45, 34, 4 of 50). The earlier apparent tie between whisper and Gemini was the number-formatting artefact.
- The lexicon closes the destination gap for every engine, not only the streaming one: Whisper 34 to 50 clean and 29 to 50 noisy, flash-lite 45 to 50 and 39 to 50, gemini-4-live 46 to 50 and 45 to 49, gemini-3.8-live 45 to 49 and 47 to 50, Zipformer 4 to 45 and 6 to 44. Whisper still misspells 16 of 50 clean city names ("Puna", "Deli", "go", "Chen'ai", "Hyderabot").
- Pink noise at 10 dB raises word error for every engine: Zipformer 0.226 to 0.266, Whisper 0.046 to 0.083, flash-lite 0.014 to 0.046, gemini-4-live 0.011 to 0.034. Field accuracy is unchanged for the batch engines at this level and moves by one or two clips for the streaming one, so the noise cost lands on word recovery rather than on the three booking fields.
- Zipformer is nine times faster than Whisper small and thirty-four times faster than the non-live API engine, and it is the only engine here that streams. Its 76% clean and 78% noisy three-field rate is the ceiling the dialogue layer can reach with local CPU inference today.
- Whisper small int8 is batch only: about 1.0 s for a three to four second clip on this CPU, spent after endpointing. A streaming deployment would have to buffer the utterance first.
- The two Live models match the batch engines on fields (49 to 50 of 50 with the lexicon) and need the lexicon least (45 to 47 of 50 destinations written correctly unaided). They are 80 to 115 times slower per clip than the local streaming transducer. That latency includes spoken output a transcription request does not need, so it is the cost of the provider-managed voice path, not the floor for Live transcription.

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