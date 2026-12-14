---
title: Cadence
sdk: docker
app_port: 7860
---

# Cadence

A local-first, full-duplex voice playground and Python runtime. The working path runs English speech through Silero VAD, streaming Zipformer, Qwen 2.5 0.5B and Kokoro on the server. It needs no API key. The default model is small and can give incorrect answers.

## Run on a Mac

Install uv, Node 24 or newer, FFmpeg and the Xcode command-line tools. Run from the repository root. The first sync may compile llama.cpp. The model installer downloads about 1.1 GB before extraction and checks the downloaded files against SHA-256 digests. Model licenses are separate from the source code.

```sh
uv sync --frozen --extra local --python 3.12
uv run --no-sync python scripts/models.py
(cd playground && npm ci && npm run build)
uv run --no-sync uvicorn cadence.api:app --host 127.0.0.1 --port 7860 --ws-max-queue 16 --ws-max-size 8192
```

Open http://127.0.0.1:7860. Use headphones. Choose Voice or Text before connecting. Ask what time it is to call the India clock, then interrupt with another question. Export JSON downloads the last 500 non-partial events including text. The server keeps session history in memory. It does not save microphone audio. Browser playback callbacks acknowledge whole phrases and cannot establish what someone physically heard.

## Results at a glance

Local fixtures, generated speech, Apple M4 CPU. Every number below is measured in this repository; limits and failure cases are in the linked reports.

| Result | Value | Report |
|---|---|---|
| EOT-Bench English, delay at 5% false cutoffs | learned 1373 ms, rules 1569 ms, silence only 1600 ms, best published 810 ms | [Report](docs/report.md) |
| SmartTurn CPU plus Cadence features (`strategy=fused`), EOT-Bench delay at 5% cutoffs | 1372 ms alone, 1346 ms refit control, 1180 ms with features; best published 810 ms | [Report](docs/report.md) |
| Interruption handling on generated speech | backchannel false stops 10/10 to 0/10, real interruptions 9/10 | [Report](docs/report.md) |
| Schema-declared tools under injected faults | gated 0 unauthorised and 0 duplicate commits, 24/24 completions | [Tools](results/TOOLS.md) |
| Clean first-attempt booking completion | 12/150 to 111/150 with the phonetic lexicon | [StressBench](results/STRESS.md) |
| Wrong transaction outcomes, 7,200 control paths | 6 to 0 with the restatement gate, completions kept | [Failures](results/FAILURES.md) |
| Unauthorised writes with the receipt gate | 0 of 4,500 | [StressBench](results/STRESS.md) |
| Held-out destinations and phrasings | 14/18 clean fields, 95% CI 0.61 to 0.94, 0 wrong | [Held-out](results/UNSEEN.md) |
| Recognition cascade | raw 422/750 fields to 462/750, 1.97x recognition cost | [DSP selection](results/ADAPTIVE-DSP.md) |
| Clean word error, streaming Zipformer | 22.6% before lexicon, 4.6% faster-whisper, 1.1 to 3.1% Gemini | [Engines](results/ENGINES.md) |
| Second recogniser as verifier | not adopted: 0 disagreements, trades 12 correct for at most 1 wrong | [Second opinion](results/VERIFY.md) |

## Protocol

GET /health returns enabled modes and session availability. GET /docs opens FastAPI documentation. Connect to /session over WebSocket with mode=local, strategy=adaptive, voice=0 and speculate=false by default. Other strategies are learned (the playground default), fused (needs `--extra smartturn` and the model from scripts/models.py), fixed and vad, and dsp=raw, spectral, wiener or cascade selects the filter chain. cascade runs raw and Wiener in parallel, decodes both and keeps the transcript that fills more booking slots, at about twice the recognition cost. Voice IDs are 0 and 1. In booking mode lexicon and echo default to true; echo=0 disables the city-and-count restatement, lexicon=0 disables the phonetic matcher. See the reservation lab below. Wait for ready, then send binary mono signed 16-bit little-endian PCM, 512 samples at 16 kHz per message. The modular runtime also accepts text, interrupt and ack messages. Each audio event carries base64 PCM, rate, turn and seq. Send an acknowledgement only after the corresponding audio buffer has finished. Session timestamps are milliseconds since connection. The endpoint event's ms is a selected silence threshold. Agent and audio ms measure model wait and synthesis respectively.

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

For a playback client, call await client.send("ack", turn=event["turn"], seq=event["seq"]) on completion. See playground/audio.ts for scheduling, queue flush and echo cancellation. Use client.audio(pcm) for real-time input.

## Other interfaces

WebRTC: install with `--extra webrtc`, then POST an SDP offer to /webrtc/offer. Events use a data channel and agent audio a track. MCP: install with `--extra mcp`; `cadence.mcp.MCPClient` exposes a stdio server's tools through `cadence.tools.ToolExecutor`. It is a Python API and is not yet called from the voice conversation. GET /metrics returns Prometheus counters and GET /benchmarks the saved results shown in the playground's Benchmarks tab. See [architecture](docs/architecture.md).

## Verification

```sh
uv run --no-sync pytest -q
uv run --no-sync ruff check cadence scripts tests benchmarks
uv run --no-sync playwright install chromium
# Start the server in a second terminal before running the next commands
uv run --no-sync python -m scripts.browser
uv run --no-sync python -m benchmarks.barge
uv run --no-sync python -m benchmarks.run
```

The browser test generates a spoken fixture, uses Chromium's file-backed microphone and saves a local recording and returned audio under evidence/. The replay scripts require that fixture. Unit tests use no live provider. See [measurements](results/README.md) for the initial observations.

## Hosting

The Dockerfile builds the same playground and runtime. Use docker compose up --build for a local container. Creating a new personal Docker Space requires HF PRO even on CPU Basic. No hosted deployment is required for the demo. For an eligible personal Hugging Face Docker Space use the root Dockerfile, CPU Basic, port 7860, MAX_SESSIONS=1 and CADENCE_ORIGINS set to a comma-separated list of allowed HTTPS origins, including the Pages frontend and the Space origin. No trailing slashes. For Cloudflare Pages use playground as root, npm run build, dist, Node 24 and VITE_API_URL set to the HTTPS Space origin. Validate WebSocket upgrade, speech latency, cold starts and microphone permissions before publishing. The container and hosted path are unverified.

Keep the public instance keyless. A private server may set GEMINI_API_KEY to expose flash and native. Defaults are FLASH_MODEL gemini-3.8-flash and LIVE_MODEL gemini-4-live; the native path connects with API version v1alpha because the Live endpoint answers 404 on v1beta for this key. Override either variable for other models. These optional modes send transcripts or audio to Google and may incur costs. Do not put keys in Vite variables. Origin checks, a five-minute deadline and a session cap do not provide authentication or spending protection.

## Release status

This is a development build. The modular runtime uses English heuristics and phrase-level reconciliation, plus a closed-vocabulary phonetic destination matcher in booking mode that is measured in [StressBench](results/STRESS.md). Local generation and synthesis work on background threads. Cancellation drops stale results but may leave an active native calculation running. The clock tool is read-only. Gemini Live delegates endpointing and history to the provider; the native path was exercised with a personal key on gemini-4-live and is timed in [Engine comparison](results/ENGINES.md).

Resumable sessions, multilingual validation, the tau-Voice and Voice Agent Bench benchmarks, voice-driven tool calling and a hosted deployment remain outside this build. No leaderboard or production readiness claim is made.

## Experimental configuration assistant

Run a local server and use the Python SDK with session(strategy="fixed", tune=True). Ask for a budget in milliseconds, say "compare both runs", "exclude speculation", "why", "confirm", "undo" or "resume". This is a deterministic command grammar over the two recorded local passes. In both-run mode it ranks the worst observed time per configuration. No performance guarantee follows from these samples. Changes are confined to the current session. Interrupting an outstanding spoken proposal clears it. The normal browser playground does not enable tuning mode by default.

Run uv run --no-sync python -m benchmarks.revise against the local server to test stale confirmation handling with text input and real audio generation. The SDK deliberately withholds playback receipts.

For a private provider test, run zsh scripts/private.zsh from this directory and visit http://127.0.0.1:7861. If no provider variable is exported, the script asks for a hidden Gemini key. GROQ_API_KEY enables optional Groq text generation with GROQ_MODEL defaulting to openai/gpt-oss-20b. No live hosted provider was tested. Stop the server with Ctrl-C.

## Reservation lab

Choose **Reservation lab** in the Runtime menu, enable **Timeout after write**, and select Voice or Text. Try the following sequence.

1. Ask for fifteen seats to Delhi on Tuesday.
2. Interrupt the readback and change it to Mumbai on Friday.
3. Wait for Acknowledged, then say Confirm. Check the SQLite write count and timeout recovery.
4. Repeat Confirm. The same reservation should still have one row.

This is a deterministic English reservation sandbox. It has no flight inventory, prices, live airline API or payment processing. Each browser session uses a separate in-memory SQLite database. The Python Booking class can also use a local file for reconnect tests. A successful transaction reflects the database state. A playback receipt indicates the browser finished the scheduled audio buffer. It cannot prove comprehension. The state field disclosed means a readback was generated. The ready status requires a complete playback receipt.

Spoken city names are matched by sound inside the destination slot, so a transcript such as "delly" or "poona" still fills Delhi or Pune. The matcher refuses when the sound is ambiguous or short, in which case the agent asks which city, and it never bypasses the readback, acknowledgement or confirm requirements. Pass lexicon=0 on the session URL to compare against the alias-only parser. A destination that came from the matcher is conditional: the readback asks for the city and the seat count, a different city, count or weekday is applied as a correction, and any retraction word in the confirmation forces a fresh readback. Receipts, new readbacks and interruptions all clear an earlier restatement, and the requirement is restored after a reconnect. Pass echo=0 to disable that gate. Measured effect on the fixtures is in [StressBench](results/STRESS.md): clean first-attempt completion went from 12 of 150 to 111 of 150, with one wrong destination match in 900 transcripts.

If the destination is still missing, try an airport code spoken using the phonetic alphabet. The supported codes are Delhi (Delta Echo Lima), Mumbai (Bravo Oscar Mike), Goa (Golf Oscar India), Hyderabad (Hotel Yankee Delta), Chennai (Mike Alpha Alpha) and Pune (Papa November Quebec). After a code, include the number and weekday in your confirmation, for example “Confirm fifteen Friday”. This English grammar accepts a single number word or digits for the challenge. Endpointing and acoustic risk are experimental heuristics. Choose Prosody + adaptive to add a pitch contour and risk adjustment. Browser echo cancellation remains on. The server always high-pass filters the signal and can additionally apply Wiener filtering or spectral subtraction. The LMS and NLMS echo experiments use synchronized reference files offline.

### Reproduce the experiments

Run the browser commands against localhost with the runtime up. The others run offline after installing the models. The generated fixtures and results are local and rerunning an experiment replaces its result files. Run benchmarks without a concurrent render for cleaner timing.

```sh
uv run --no-sync python -m scripts.browser
uv run --no-sync python -m benchmarks.fixtures
uv run --no-sync python -m benchmarks.voice
uv run --no-sync python -m scripts.reservation_demo
uv run --no-sync python -m scripts.film
# Stop the local server here
uv run --no-sync python -m benchmarks.transactions
uv run --no-sync python -m benchmarks.stress
uv run --no-sync python -m benchmarks.recognition
uv run --no-sync python -m benchmarks.adaptive_dsp
uv run --no-sync --with faster-whisper python -m benchmarks.engines
uv run --no-sync python -m benchmarks.corpus
uv run --no-sync python -m benchmarks.matrix
uv run --no-sync python -m benchmarks.repair
```

The recorded run is documented in [StressBench results](results/STRESS.md), the engine comparison is in [Engine comparison](results/ENGINES.md), the per-utterance DSP selection study is in [Recognition-aware DSP selection](results/ADAPTIVE-DSP.md), the held-out destination check is in [Held-out destinations](results/UNSEEN.md), the incorrect-commit investigation and restatement gate are in [Incorrect commits](results/FAILURES.md), stage latency is in [Latency](results/LATENCY.md), and the second-recogniser experiment is in [Second opinion](results/VERIFY.md). The lab-film directory contains the HyperFrames composition. After a new capture adjust its timings to the new trace before rendering. The video and generated model/audio assets are excluded from Git.
