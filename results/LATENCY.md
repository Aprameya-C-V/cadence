# Latency, local pipeline

14 December 2026 · Apple M4 · 16 GB · CPU inference · local models only

## What is measured

Two things, both local so no hosted call is involved:

1. Streaming recognition: all 50 clean corpus clips decoded through the Zipformer transducer, timing the accept-and-decode loop per clip and expressing it as a real-time factor.
2. Runtime turns: 12 text turns per strategy through the public WebSocket SDK against a running local server, timing from send to the first agent text, the first synthesized audio, and the end of the response. Agent and synthesis times also come from the server events, so client and server agree.

Not measured: endpointing delay from real microphone audio, interruption-to-stop, WebRTC transport, and every hosted stage. Those need audio-driven sessions and, for Gemini Live, hosted calls. Text input is deliberate here so the model and synthesis stages are isolated.

Run: `uv run --no-sync python -m benchmarks.latency` with the server up · Data in [latency.json](latency.json).

## Recognition

| Stage | p50 | p90 | p95 | max | n |
|---|---:|---:|---:|---:|---:|
| Per clip, seconds | 0.095 | 0.104 | 0.105 | 0.107 | 50 |
| Real-time factor | 0.032 | 0.033 | 0.033 | 0.034 | 50 |

A three to four second utterance is decoded in about 95 ms, roughly 31 times faster than real time. This is the streaming model, so partial transcripts are available during that window.

## Runtime turns, text input

| Strategy | Connect | Text to agent text p50 / p95 | Text to first audio p50 / p95 | Agent stage p50 | Synthesis stage p50 |
|---|---:|---|---|---:|---:|
| fixed | 0.022 s | 0.302 / 0.339 s | 1.362 / 1.384 s | 0.301 s | 1.048 s |
| adaptive | 0.021 s | 0.320 / 0.421 s | 1.366 / 1.478 s | 0.320 s | 1.051 s |

n is 12 turns per strategy. p99 is not reported: twelve samples cannot support it.

## Reading

- The local reply is synthesis-bound. Kokoro takes about 1.05 s for a 35-word answer, the Qwen 0.5B stage about 0.30 s, and the gap between the two is under 20 ms of runtime overhead.
- The 800 ms target is not met locally: p50 to first audio is 1.36 s. Cutting the answer length or using a smaller/faster voice is the lever, not the model stage.
- Streamed synthesis would start playback before the full answer is generated; the current runtime synthesizes phrase by phrase but sends audio only after each phrase completes, so first audio waits for the first phrase.
- The streaming recogniser is not the bottleneck: 95 ms for a whole clip against 1.36 s to answer.
- Endpointing, barge-in and hosted latency remain unmeasured, so no end-to-end conversational number should be quoted yet.
## Recognition cascade cost

The runtime now offers `dsp=cascade`, which streams the audio through the raw and Wiener front ends at the same time, decodes both, and keeps the transcript that fills more booking slots, ties going to raw. It uses no ground truth. Measured over the 50 clean clips:

| Path | p50 per clip | p95 per clip |
|---|---:|---:|
| Single front end | 0.126 s | 0.141 s |
| Raw + Wiener cascade | 0.249 s | 0.282 s |

The cascade costs 1.97 times the recognition work per utterance. Decision time after the last frame is 23 ms in a live session, because both streams are already decoded; the steady cost is the doubled per-frame decode, not the decision.

Verified through the WebSocket runtime on a live utterance: raw gave "book eighth seats to chinay on wednesday" (two slots), Wiener gave "book eight seats to chinai on wednesday" (three slots), the cascade chose Wiener and the readback became "8 seats to Chennai on Wednesday".

## Synthesis chunking: measured, reverted

First audio waits for the first synthesized sentence. Splitting replies into 60-character chunks was measured end to end and made first audio slightly worse, because the first sentence is already the chunk: p50 1.36 to 1.41 s, p90 1.38 to 1.74 s. Reverted. Cutting first audio further needs word-level streaming synthesis, which the offline Kokoro path here does not provide.