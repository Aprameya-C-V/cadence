<div align="center">

# Cadence

**A local-first, full-duplex voice agent runtime.** Runs on CPU with local models and needs no API key.

[![CI](https://github.com/Aprameya-C-V/cadence/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/Aprameya-C-V/cadence/actions/workflows/test.yml)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![uv](https://img.shields.io/badge/managed%20with-uv-DE5FE9)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-326%20passing-brightgreen)](tests/)
[![Inference](https://img.shields.io/badge/inference-CPU%20only-orange)](docs/architecture.md)
[![API key](https://img.shields.io/badge/API%20key-not%20required-blue)](#quick-start)
[![Status](https://img.shields.io/badge/status-research%20prototype-yellow)](docs/report.md)

</div>

> **Two ideas drive Cadence:** end a turn sooner without cutting the speaker off, and never act on something the caller has not heard and confirmed.

All numbers below are measured on generated speech on an Apple M4 (16 GB, CPU only), not on human speakers. The full technical report is in [docs/report.md](docs/report.md).

## Architecture

```mermaid
flowchart LR
    A[Microphone<br/>16 kHz PCM] --> B[High-pass / Wiener / Spectral]
    B --> C[Silero VAD + streaming Zipformer]
    C --> D{Endpoint strategy}
    D --> E[Qwen 2.5 0.5B / Gemini / Groq]
    E --> F[Kokoro TTS, phrase by phrase]
    F --> G[Playback with phrase receipts]
    G -. receipt .-> H[Transaction gate]
    H --> I[(SQLite commit)]
```

```mermaid
stateDiagram-v2
    [*] --> Collecting
    Collecting --> Reviewing: readback generated
    Reviewing --> Ready: playback receipt
    Ready --> Confirmed: confirmation bound to the draft version
    Ready --> Reviewing: correction, new readback or interrupt
    Confirmed --> [*]: one row, idempotent by key
```

The modular pipeline is where Cadence's behaviour lives, because every stage is observable and cancellable. A native Gemini Live path is also available as a thin relay. More detail in [docs/architecture.md](docs/architecture.md).

## Results at a glance

| Result | Value | Report |
|---|---|---|
| EOT-Bench English, delay at 5% false cutoffs | learned 1373 ms, rules 1569 ms, silence only 1600 ms, best published 810 ms | [Report](docs/report.md) |
| SmartTurn CPU plus Cadence features (`strategy=fused`) | 1372 ms alone, 1346 ms refit control, 1180 ms with features | [Report](docs/report.md) |
| Interruption handling on generated speech | backchannel false stops 10/10 to 0/10, real interruptions 9/10 | [Report](docs/report.md) |
| Schema-declared tools under injected faults | gated 0 unauthorised and 0 duplicate commits, 24/24 completions | [Tools](results/TOOLS.md) |
| Clean first-attempt booking completion | 12/150 to 111/150 with the phonetic lexicon | [StressBench](results/STRESS.md) |
| Wrong outcomes across 7,200 booking control paths | 6 to 0 with the restatement gate, completions kept | [Failures](results/FAILURES.md) |
| Unauthorised writes with the receipt gate | 0 of 4,500 | [StressBench](results/STRESS.md) |
| Held-out destinations and phrasings | 14/18 clean fields, 95% CI 0.61 to 0.94, 0 wrong | [Held-out](results/UNSEEN.md) |
| Recognition cascade (`dsp=cascade`) | raw 422/750 fields to 462/750, 1.97x recognition cost | [DSP selection](results/ADAPTIVE-DSP.md) |
| Clean word error | Zipformer 22.6%, faster-whisper 4.6%, Gemini 1.1 to 3.1% | [Engines](results/ENGINES.md) |
| Second recogniser as verifier | not adopted: 0 disagreements, would trade 12 correct for at most 1 wrong | [Second opinion](results/VERIFY.md) |

What did not work is kept in the reports too: noise suppression hurt recognition on its own, the second recogniser never disagreed, and splitting replies into smaller synthesis chunks did not move first audio.

## Quick start

You need `uv`, Node 24 or newer, FFmpeg and the Xcode command-line tools. The first sync may compile `llama.cpp`. The model installer downloads about 1.1 GB (VAD, streaming Zipformer, Kokoro, Qwen GGUF, SmartTurn) and checks each file against its SHA-256 digest.

```sh
uv sync --frozen --extra local --python 3.12
uv run --no-sync python scripts/models.py
(cd playground && npm ci && npm run build)
uv run --no-sync uvicorn cadence.api:app --host 127.0.0.1 --port 7860 --ws-max-queue 16 --ws-max-size 8192
```

Open http://127.0.0.1:7860 and use headphones. Choose Voice or Text before connecting. Ask what time it is to call the India clock, then interrupt with another question. Export JSON downloads the last 500 non-partial events including text. The server keeps session history in memory and does not save microphone audio. A playback callback acknowledges a phrase buffer; it cannot prove that a person heard it.

## What is in the build

| Area | Capabilities |
|---|---|
| Voice loop | High-pass or optional Wiener / spectral front end, Silero VAD, streaming Zipformer, Qwen 2.5 0.5B, Kokoro synthesis in two voices |
| Endpointing | `learned` (default), `fused` (SmartTurn CPU plus Cadence features), `adaptive`, `prosody`, `vad`, `fixed` |
| Barge-in | Playback pauses on speech and resumes for acknowledgements or noise; stop rules separate real interruptions from backchannels |
| Speculation | Drafts a reply during silence and drops it if the caller continues (off by default) |
| Transactions | Playback-gated reservation sandbox, schema-declared tools with the same safeguards, MCP adapter |
| Transports | WebSocket `/session`, WebRTC `/webrtc/offer`, Python SDK |
| Observability | `/metrics` Prometheus counters, `/benchmarks` saved results, playground Benchmarks tab and session performance strip |
| Optional providers | Gemini Flash and Groq text, Gemini Live native relay (private server only) |

## Interfaces

### Python SDK

```python
import asyncio
from cadence.sdk import session

async def example():
    async with session(strategy="fixed") as client:
        await client.send("text", text="What time is it?")
        async for event in client.events():
            if event["type"] == "agent":
                print(event["text"])
            if event["type"] in ("complete", "error"):
                break

asyncio.run(example())
```

For a playback client, call `await client.send("ack", turn=event["turn"], seq=event["seq"])` after the audio buffer finishes playing. Use `client.audio(pcm)` for real-time input of 512 signed 16-bit samples.

### WebSocket

Connect to `/session` with query parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `mode` | `local` | `local`, `booking`, `flash`, `groq`, `native` |
| `strategy` | `adaptive` | `learned`, `fused`, `adaptive`, `prosody`, `vad`, `fixed` |
| `dsp` | `raw` | `raw`, `wiener`, `spectral`, `cascade` (raw and Wiener decoded in parallel) |
| `voice` | `0` | `0` or `1` |
| `speculate` | `false` | draft replies during silence |
| `tune` | `false` | session configuration assistant |
| `fault` | `false` | inject a timeout after commit in booking mode |
| `lexicon` | `true` | phonetic destination matcher in booking mode |
| `echo` | `true` | city and seat count restatement in booking mode |

Wait for `ready`, then send binary mono signed 16-bit little-endian PCM, 512 samples at 16 kHz per message. JSON messages are `text`, `interrupt` and `ack`. Each audio event carries base64 PCM, rate, turn and seq. Session timestamps are milliseconds since connection; the `endpoint` event reports the chosen silence threshold, and `agent` and `audio` events report model wait and synthesis time. `dsp=cascade` adds a `dsp` event with the chosen front end, both transcripts and both confidence scores.

`/health` lists enabled modes and availability, `/docs` opens the FastAPI reference, and `/benchmarks` returns the saved results.

### Other interfaces

- **WebRTC**: install with `--extra webrtc`, POST an SDP offer to `/webrtc/offer`. Events use a data channel and agent audio a track.
- **MCP**: install with `--extra mcp`. `cadence.mcp.MCPClient` exposes a stdio server's tools through `cadence.tools.ToolExecutor`. It is a Python API and not yet called from the voice conversation.
- **Fused endpointing**: install with `--extra smartturn` and the model from `scripts/models.py`.

### Private providers

Keep a public instance keyless. A private server can set `GEMINI_API_KEY` to enable Flash and native modes, and `GROQ_API_KEY` for Groq text generation. Run `zsh scripts/private.zsh` and visit http://127.0.0.1:7861; it asks for a hidden key when none is exported.

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | unset | enables Flash and native modes |
| `FLASH_MODEL` | `gemini-3.8-flash` | text model for Flash mode |
| `LIVE_MODEL` | `gemini-4-live` | native relay model (connects with API version v1alpha) |
| `GROQ_API_KEY` | unset | enables Groq text mode |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | Groq model |
| `MAX_SESSIONS` | `2` | concurrent session cap |
| `CADENCE_ORIGINS` | localhost list | allowed HTTPS origins, comma separated |
| `VITE_API_URL` | same origin | frontend to backend origin |

Provider modes send transcripts or audio to the provider and may incur cost. Never put keys in Vite variables.

## Reservation lab

Choose **Reservation lab** in the Runtime menu, optionally enable **Timeout after write**, and select Voice or Text.

1. Ask for fifteen seats to Delhi on Tuesday.
2. Interrupt the readback and change it to Mumbai on Friday.
3. Wait for Acknowledged, then say Confirm. Check the SQLite write count and timeout recovery.
4. Repeat Confirm. The same reservation should still have one row.

This is a deterministic English sandbox with no inventory, prices, airline API or payment. Each browser session uses an in-memory SQLite database; the Python `Booking` class can use a file for reconnect tests.

How the gate works:

- A write needs a generated readback, a playback receipt for that version, and an explicit confirmation bound to it. Changing a detail or interrupting invalidates the acknowledgement; a stale confirmation never commits.
- Spoken city names are matched by sound inside the destination slot, so "delly" or "poona" still fill Delhi or Pune. The matcher refuses when the sound is ambiguous or short and asks which city instead.
- A destination from the matcher is conditional: the readback asks for the city and the seat count. A different city, count or weekday is applied as a correction, and any retraction word forces a fresh readback. Receipts, new readbacks and interruptions clear an earlier restatement, and the requirement survives a reconnect.
- If no city is recognised, an airport code spoken in the phonetic alphabet works: Delhi (Delta Echo Lima), Mumbai (Bravo Oscar Mike), Goa (Golf Oscar India), Hyderabad (Hotel Yankee Delta), Chennai (Mike Alpha Alpha), Pune (Papa November Quebec). After a code, confirm with the number and weekday, for example "Confirm fifteen Friday".
- `lexicon=0` disables the matcher and `echo=0` disables the restatement gate on the session URL.

## Reproduce the experiments

Run browser-driven commands against a local server. Offline benchmarks need the models installed. Rerunning an experiment replaces its result file, and benchmarks run cleaner without a concurrent render.

```sh
# Server up on 127.0.0.1:7860
uv run --no-sync python -m scripts.browser
uv run --no-sync python -m benchmarks.fixtures
uv run --no-sync python -m benchmarks.voice
uv run --no-sync python -m scripts.reservation_demo
uv run --no-sync python -m scripts.film
# Server can be stopped here
uv run --no-sync python -m benchmarks.transactions
uv run --no-sync python -m benchmarks.matrix
uv run --no-sync python -m benchmarks.repair
uv run --no-sync python -m benchmarks.adaptive_dsp
uv run --no-sync --with faster-whisper python -m benchmarks.engines
uv run --no-sync python -m benchmarks.unseen
uv run --no-sync python -m benchmarks.verify
uv run --no-sync python -m benchmarks.latency
uv run --no-sync python -m benchmarks.runtime_bench
uv run --no-sync python -m benchmarks.invariants
uv run --no-sync python -m benchmarks.rescore
```

Tests and lint:

```sh
uv run --no-sync pytest -q
uv run --no-sync ruff check cadence scripts tests benchmarks
```

Benchmark reports: [StressBench](results/STRESS.md), [Failures](results/FAILURES.md), [Engines](results/ENGINES.md), [DSP selection](results/ADAPTIVE-DSP.md), [Held-out](results/UNSEEN.md), [Latency](results/LATENCY.md), [Second opinion](results/VERIFY.md), [Tools](results/TOOLS.md), and the [technical report](docs/report.md). EOT-Bench scripts are in `benchmarks/eot.py`, `benchmarks/eot_fusion.py` and `benchmarks/eot_smart.py`; their output is in `results/eot/`.

## Hosting

The Dockerfile builds the playground and runtime for CPU only. `docker compose up --build` runs it locally. Creating a new personal Docker Space needs Hugging Face PRO even on CPU Basic, and no hosted deployment is required for the demo.

<details>
<summary>Hugging Face Docker Space and Cloudflare Pages notes</summary>

For an eligible personal Hugging Face Docker Space, the Space README needs this frontmatter block at the very top, then CPU Basic, port 7860 and `MAX_SESSIONS=1`:

```yaml
---
title: Cadence
sdk: docker
app_port: 7860
---
```

Set `CADENCE_ORIGINS` to comma-separated HTTPS origins including the Pages frontend and the Space origin. For Cloudflare Pages: root `playground`, `npm run build`, output `dist`, Node 24, `VITE_API_URL` set to the Space origin. Validate WebSocket upgrade, speech latency, cold starts and microphone permissions before publishing. The container and hosted path are unverified.

</details>

## Limits

- Development build. Recognition and the learned endpoint are English only; phrase-level playback receipts do not prove comprehension.
- No authentication. Origin checks, a five-minute session deadline and a session cap are not spending protection.
- Cancelling a reply drops its result, but a native inference call already running finishes in the background.
- Persistence is one SQLite file per booking session, one process, no extra service.
- Resumable sessions, multilingual validation, tau-Voice and Voice Agent Bench, voice-driven tool calling and a hosted deployment remain outside this build.
- No production readiness or leaderboard claim is made.

## Repository layout

```text
cadence/        runtime, speech, providers, booking, tools, MCP, WebRTC, metrics, SDK
playground/     React + TypeScript UI (conversation, reservation lab, benchmarks)
benchmarks/     measurement scripts and benchmark harnesses
results/        saved measurements, reports and charts
docs/           technical report and architecture notes
scripts/        model installer, browser capture, demo and private server helpers
tests/          unit and integration tests, no live provider needed
demo/, lab-film/ HyperFrames composition sources for the demo videos
Dockerfile      CPU-only container image
```

## More

- [Technical report](docs/report.md)
- [Architecture](docs/architecture.md)
- [An earlier replay record](results/README.md)
