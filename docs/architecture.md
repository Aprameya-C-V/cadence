# Architecture

## Two execution modes

```text
Modular   mic ─▶ high-pass / Wiener ─▶ Silero VAD + Zipformer ─▶ endpoint ─▶ provider ─▶ Kokoro ─▶ playback
Native    mic ─▶ Gemini Live ─▶ playback          (provider owns endpointing and history)
```

The modular pipeline is where Cadence's behaviour lives, because every stage can
be observed and cancelled. The native path is a thin relay.

## Modules

| Module | Responsibility |
|---|---|
| `cadence/runtime.py` | One session: frames in, turns, interruption, speculation, events out |
| `cadence/turns.py` | Rule endpointing and playback accounting |
| `cadence/eot_model.py` | Learned end-of-turn score and its live wrapper |
| `cadence/speech.py` | Recogniser, voice activity detector, synthesiser |
| `cadence/providers.py` | Local Qwen, Gemini Flash, Gemini Live, Groq |
| `cadence/booking.py` | Spoken reservation dialogue with receipt-gated commit |
| `cadence/tools.py` | The same safeguards for any schema-declared tool |
| `cadence/mcp.py` | MCP server tools exposed through `tools.py` |
| `cadence/api.py`, `cadence/webrtc.py` | WebSocket and WebRTC transports |
| `cadence/observe.py` | `/metrics` counters and `/benchmarks` results |
| `cadence/sdk.py` | Python client |

A transport only has to give `Session.run` something with `receive()` and give
it an `emit` coroutine, so the runtime does not know which one is in use.

## A turn

1. Each 32 ms frame is filtered, run through the VAD and decoded incrementally.
2. An endpoint strategy turns the partial transcript and silence into a delay.
   `fixed`, `vad`, `adaptive` and `prosody` are rules. `learned` is a logistic
   regression over silence length, last word, earlier pauses, loudness and pitch
   before the silence, and whether the agent had asked a question.
3. With speculation on, a draft reply starts during the silence. It is dropped if
   speech resumes or the transcript changes, and is never played before commit.
4. The reply is synthesised phrase by phrase. Each phrase is remembered until the
   client acknowledges it.
5. Speech during a reply interrupts it. History keeps only acknowledged phrases.

## Why actions are gated on playback

A voice agent's mistake is hard to see: the caller hears a readback, or a part of
one, or none. So a sensitive action needs, in order: a readback of the exact
arguments, a receipt that it finished playing, and a confirmation bound to a hash
of those arguments. Changing an argument or interrupting invalidates it. Each
call has an idempotency key; a timeout after a possible write is `uncertain` and
is looked up by key, never retried. A tool that cannot be asked what happened
stays `uncertain`.

A playback receipt proves the client finished a buffer. It does not prove that a
person heard or understood it.

## Limits by design

- Sessions are in memory and capped (`MAX_SESSIONS`, five minutes). There is no
  authentication, so a public instance should run keyless.
- Audio queues are fixed-size frames; microphone audio is not saved.
- Recognition and the learned endpoint are English only.
- Cancelling a reply drops its result, but a native inference call already
  running on a thread finishes in the background.
- Persistence is SQLite, not PostgreSQL: one process, one file, no extra service.
