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

## Protocol

GET /health returns enabled modes and session availability. GET /docs opens FastAPI documentation. Connect to /session over WebSocket with mode=local, strategy=adaptive, voice=0 and speculate=false by default. Other strategies are fixed and vad. Voice IDs are 0 and 1. Wait for ready, then send binary mono signed 16-bit little-endian PCM, 512 samples at 16 kHz per message. The modular runtime also accepts text, interrupt and ack messages. Each audio event carries base64 PCM, rate, turn and seq. Send an acknowledgement only after the corresponding audio buffer has finished. Session timestamps are milliseconds since connection. The endpoint event's ms is a selected silence threshold. Agent and audio ms measure model wait and synthesis respectively.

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

Keep the public instance keyless. A private server may set GEMINI_API_KEY to expose flash and native. Override FLASH_MODEL and LIVE_MODEL for available models. These optional modes send transcripts or audio to Google and may incur costs. Do not put keys in Vite variables. Origin checks, a five-minute deadline and a session cap do not provide authentication or spending protection.

## Release status

This is a development build. The modular runtime uses English heuristics and phrase-level reconciliation. Local generation and synthesis work on background threads. Cancellation drops stale results but may leave an active native calculation running. The clock tool is read-only. Gemini Live delegates endpointing and history to the provider and has not been exercised with a live credential.

WebRTC, MCP and transactional tools, resumable sessions, multilingual validation, the public benchmark adapters and the full evaluation dashboard remain outside this build. No leaderboard or production readiness claim is made.

## Experimental configuration assistant

Run a local server and use the Python SDK with session(strategy="fixed", tune=True). Ask for a budget in milliseconds, say "compare both runs", "exclude speculation", "why", "confirm", "undo" or "resume". This is a deterministic command grammar over the two recorded local passes. In both-run mode it ranks the worst observed time per configuration. No performance guarantee follows from these samples. Changes are confined to the current session. Interrupting an outstanding spoken proposal clears it. The normal browser playground does not enable tuning mode by default.

Run uv run --no-sync python -m benchmarks.revise against the local server to test stale confirmation handling with text input and real audio generation. The SDK deliberately withholds playback receipts.

For a private provider test, run zsh scripts/private.zsh from this directory and visit http://127.0.0.1:7861. If no provider variable is exported, the script asks for a hidden Gemini key. GROQ_API_KEY enables optional Groq text generation with GROQ_MODEL defaulting to openai/gpt-oss-20b. No live hosted provider was tested. Stop the server with Ctrl-C.
