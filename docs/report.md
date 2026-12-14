# Cadence technical report

14 December 2026 · Apple M4, 16 GB, CPU only · local models

## Summary

Cadence is a voice agent runtime built to test two ideas: end a turn sooner
without cutting the speaker off, and never act on something the caller has not
heard and confirmed. The second holds in deterministic tests. The first is only
partly met: a small learned score clearly beats silence timing but is far from
the best published detectors.

## Targets against results

| Target | Result | Met |
|---|---|---|
| Endpointing below 750 ms at 5% cutoffs | 1373 ms (learned, EOT-Bench English) | No |
| End of speech to first audio, p50 below 800 ms | p50 1.32 s (fused) and 1.70 s (learned), 20 turns each ([results](../results/e2e.json)) | No |
| Task completion 10 points over the unmodified baseline | +66 points on generated booking audio with the city matcher (8% to 74% clean); not a public benchmark | Internal only |
| Public agent benchmark (tau-Voice) | not run: it needs a hosted model and user simulator | No |
| Core tests with no GPU or external model | yes | Yes |

## End-of-turn detection

[LiveKit EOT-Bench](https://github.com/livekit/eot-bench) English: 2,288 human
turns, 4,049 silences. Cadence was scored on the grid the published models use
and compared with the official `compare-models` code. Mean delay after the true
end of a turn, lower is better. Full table: [report](../results/eot/report.md).

| Detector | 5% cutoffs | 10% cutoffs |
|---|---:|---:|
| LiveKit Turn Detector v1.1 | 810 ms | 414 ms |
| **Cadence learned** | **1373 ms** | **959 ms** |
| SmartTurn v3.2 | 1384 ms | 956 ms |
| Cadence adaptive rules | 1569 ms | 1059 ms |
| Silence only (VAD baseline) | 1600 ms | 1130 ms |

Read these with three cautions.

- **The learned score was trained on this benchmark's own turns.** Each turn is
  scored by a model that did not see it (five folds, grouped by conversation
  where ids allow; accented turns carry no grouping). SmartTurn had no such
  advantage, so matching it is not beating it. This is not a leaderboard entry.
- Policy thresholds are chosen on the evaluated data, as for every row.
- The adaptive rules gain little because the recogniser emits no punctuation,
  so only their trailing-word rule ever fires.

## Adding Cadence's context to published detectors

A second stage (boosted trees) was fitted over each published detector's score.
Because that stage learns from benchmark turns and the detector did not, each
detector was also refitted with silence length only. Only the gap between those
two columns is due to Cadence's pause, word and pitch features.
[Full table](../results/eot/fusion/report.md).

| Detector, delay at 5% / 10% cutoffs | As published | + silence (control) | + Cadence features |
|---|---:|---:|---:|
| SmartTurn v3.2 | 1384 / 956 ms | 1297 / 832 ms | **1114 / 734 ms** |
| LiveKit v1.1-mini | 1124 / 738 ms | 1164 / 726 ms | **1038 / 677 ms** |
| LiveKit v1.1 | 810 / 414 ms | 651 / 363 ms | 656 / 371 ms |

- The features help both open-weight detectors, by 126 to 183 ms at 5% cutoffs
  against the control. SmartTurn with them is level with LiveKit v1.1-mini.
- They add nothing to LiveKit v1.1. Its improvement comes from refitting alone
  and is not a Cadence result.
- No interval was estimated, and none of this is a leaderboard entry.

### The version that runs live

`strategy=fused` runs SmartTurn's 8.7 MB CPU model inside Cadence, about 36 ms
per check, with the trees on top. Same benchmark, same method
([table](../results/eot/smart/report.md)):

| Delay at 5% / 10% cutoffs | |
|---|---:|
| SmartTurn CPU alone | 1372 / 946 ms |
| + silence (control) | 1346 / 833 ms |
| **+ Cadence features** | **1180 / 764 ms** |
| LiveKit v1.1-mini, published | 1124 / 738 ms |

On the 30 generated requests it commits 0.42 s after speech ends (learned
0.82 s, fixed rule 0.69 s) with no request cut short, but it cut 3 of 8 paused
requests at 700 ms where the learned score cut none. It is faster and less
patient. The trees are fitted on EOT-Bench turns.

## Runtime behaviour

[Runtime Bench](../benchmarks/runtime_bench.py) drives the real session with
generated speech. The first run exposed faults that unit tests had missed.

| During an agent reply | First run | Now |
|---|---|---|
| "Yeah" or "okay" cut the reply | 10/10 | 0/10 |
| The agent's own voice cut the reply | 3/3 | 0/3 |
| Noise cut the reply | 1/9 | 0/9 |
| Real interruption detected | 10/10 | 9/10 |
| Onset to interruption, p50 / p95 | 0.79 / 0.82 s | 0.82 / 1.33 s |

The price is one missed interruption and a slower tail. In `cadence/bargein.py`,
a short utterance over a reply now counts only if it has a stop word, "no" or a
booking detail, because the recogniser turns murmurs into words such as
"unharmed". So a short free-form answer given over a reply ("Tokyo") is dropped.
These rules were chosen from the same fixtures, so "Now" is a regression check,
not an independent estimate.

End of turn on the same fixtures: the learned score never cut a 700 ms pause
(rules with 500 ms of silence cut 1 of 8) but answers about 120 ms later.

Speculative drafts were mostly thrown away (13 of 16 and 13 of 20) for little or
no gain at the median, so it stays off by default.

Four concurrent sessions work but each then waits about 6 s, queued on the
single synthesiser, so the default cap of two is kept.

## Pause, then decide

Playback now pauses as soon as speech is heard and resumes if it was only an
acknowledgement or noise. On 150 generated clips
([result](../results/interrupts.json), `benchmarks/interrupts.py`):

| Clips | Paused | Reply dropped |
|---|---:|---:|
| 80 real interruptions | 80 | 77 (96%) |
| 40 acknowledgements | 38 | 6 |
| 18 noise | 6 | 0 |
| 12 echo of the agent | 12 | 2 |

- Onset to pause signal: p50 276 ms, p95 439 ms. Onset to dropping the reply:
  p50 1.14 s, p95 1.46 s.
- These are server-side times in audio time. Network and speaker latency are not
  included, so when playback audibly stops has not been measured.
- The earlier 0 of 10 false stops on acknowledgements does not hold on this
  larger set: it is 6 of 40. Echo here bypasses the browser's echo cancellation.
- The playground honours the pause. It has not been tried with a microphone, and
  WebRTC clients do not act on it yet.

## End of speech to first audio

20 live turns each at real-time pace, Apple M4 16 GB, CPU only, Silero VAD,
streaming Zipformer, Qwen2.5-0.5B Q4 and Kokoro ([result](../results/e2e.json),
`benchmarks/e2e.py`). Server side; client playback latency is not included.

| Strategy | p50 | p95 | p99 |
|---|---:|---:|---:|
| learned (default) | 1.70 s | 2.30 s | 2.64 s |
| fused | 1.32 s | 1.73 s | 1.84 s |

With 20 turns, p99 is effectively the slowest turn. Both miss the 800 ms target,
and fused is faster partly because it waits less through pauses.

## Booking failures

Of 150 clean first tries (50 requests, three identical repeats), 39 failed
(13 requests). All were recognition errors: 7 requests had only a misheard count
("too", "eighth", "ate"), 4 only a misheard city ("moy" for Mumbai) and 2 both.
None wrote a wrong booking.

Counts directly before "seats" are now repaired. Rescoring the saved transcripts
([result](../results/rescore.json)) gives 132 of 150 (88%, from 74%), with
unauthorized writes still 0. The repair was chosen from these failures, so it
needs a new set of requests to confirm. The same 6 wrong-detail writes at 0 dB
noise exist before and after it: the scripted caller confirms without listening.

## Safeguards

| Test | Permissive | Gated |
|---|---:|---:|
| Unauthorised writes, 4,500 reservation runs | 784 | 0 |
| Unauthorised commits, travel, commerce and cloud fault scenarios | 15 | 0 |
| Duplicate commits, same scenarios | 3 | 0 |
| Correct completions, same scenarios | 3/24 | 24/24 |

These are deterministic scripts against sandboxes. They show the rules do what
they say, not how often real callers hit these cases. See [tools](../results/TOOLS.md).

## What did not work

- Noise suppression made recognition worse on its own
  ([recognition](../results/VERIFY.md), [selection](../results/ADAPTIVE-DSP.md)).
- A second recogniser never disagreed with the first and would have cost more
  than it saved ([second opinion](../results/VERIFY.md)).
- Splitting replies at 60 characters did not speed up first audio
  ([latency](../results/LATENCY.md)).

## Not done

- Human speaker tests, including Indian English and Kannada-English.
- tau-Voice and Voice Agent Bench.
- Voice-driven calls to the general tools and MCP; the spoken flow is bookings only.
- Booking over WebRTC, and resumable sessions.
- Container build and hosted deployment are untested.
- The LiveKit detectors are compared through published scores only.

## Reproduce

```sh
uv sync --frozen --extra local --extra mcp --extra webrtc
uv run --no-sync pytest -q
uv run --no-sync python -m benchmarks.runtime_bench
uv run --no-sync python -m benchmarks.invariants
# EOT-Bench: see the headers of benchmarks/eot.py and benchmarks/eot_fusion.py
```
