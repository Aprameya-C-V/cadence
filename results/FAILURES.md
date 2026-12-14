# Incorrect commits: investigation and gate

14 December 2026 · Apple M4 · 16 GB · local fixtures

## What went wrong

The lexicon-enabled full policy recorded six incorrect transaction outcomes across the 7,200 scripted control paths. They come from two recognised first turns, each of which is replayed through three authorised continuations (normal, duplicate, post-commit timeout):

| Transcript | Expected | Lexicon destination | Parsed count | Parsed day |
|---|---|---|---:|---|
| "fifteen seeks to chun on tuesday" | 2 to Chennai on Tuesday | Chennai | 15 | Tuesday |
| "fifteen seeks to queen on thursday" | 15 to Pune on Thursday | Chennai | 15 | Thursday |

The first is a phantom match: "chun" phonetically matches Chennai, but the destination was never spoken as Chennai; that row is a wrong destination that happens to be right, and its real error is the seat count, where "two seats" was heard as "fifteen". The second is a genuine phantom destination: "queen" collapses onto the Chennai key while the intended city was Pune.

Both are failures of the first turn only. The receipt gate, the version-bound acknowledgement and the idempotency key all behave correctly; the harness models a caller who confirms without listening, so nothing downstream catches the wrong draft.

## The gate

`Booking(..., echo=True)` adds the rule that a destination obtained through the phonetic matcher, rather than an exact alias, is not authoritative until the caller restates it. The readback becomes "N seats to CITY on DAY. Say confirm, the city name and the seat count." and the confirmation must carry both the city and the count:

- A different city is treated as a correction and bumps the draft version.
- A different count is treated as a correction of the count.
- A missing city or count re-asks without invalidating the existing acknowledgement.
- A matching city and count completes the commit path unchanged; the receipt, version and idempotency gates still apply.

Exact aliases skip the echo, so typed or cleanly recognised requests are unaffected.

## Measured tradeoff

Seven arms were re-run on the same 900 recognised transcripts (the evaluator only, no re-recognition):

| Arm | Unauthorised writes / 4,500 | Wrong details / 7,200 | Correct completions / 7,200 |
|---|---:|---:|---:|
| Receipt and acoustic gate | 0 | 0 | 171 |
| Receipt and acoustic gate, lexicon | 0 | 6 | 1,389 |
| Receipt and acoustic gate, lexicon, echo gate, caller restates city and count | 0 | 0 | 1,389 |
| Receipt and acoustic gate, lexicon, echo gate, caller says only "confirm" | 0 | 0 | 171 |

An attentive caller keeps every correct completion and loses the six incorrect ones: they become unresolved instead of wrong. An inattentive caller who says only "confirm" gets back to the alias-only completion rate, because the gate refuses to authorise a phonetic draft without the restatement.

## What this does and does not establish

- It establishes that the wrong commits were a first-turn recognition problem that a restatement gate can remove without costing correct completions, when the caller participates.
- It does not establish that a real caller will participate. The gate trades a wrong booking for a failed one, which is the correct direction for an irreversible action, but the rate of failed bookings for real speakers is unmeasured.
- The remaining field-level risk is the seat count: "two" heard as "fifteen" is a recognition error the gate now corrects only because the caller repeats the count.
- Concurrency and process-kill recovery are covered by the idempotency key and the on-disk SQLite file, but no parallel-session load test was run.
## Second review: three further failures

Three more failure modes were found by inspection after the first gate landed. All three are now fixed and covered by tests.

### Premature authorization

A restatement could be recorded while the readback was still unacknowledged. The confirm path stored "the caller echoed the city" and only the commit was blocked for lack of a receipt; when the receipt arrived, the earlier echo was still in force, so a plain "confirm" completed. Fix: a receipt, a fresh readback and an interruption all clear the restatement. A confirmation only counts if it carries the city and count after the receipt for the current version.

### Reconnection

The restatement requirement existed only in memory. Reopening the session restored destination, day and count from SQLite, and a plain "confirm" then committed a phonetic destination. Fix: `echo_needed` and `destination_confidence` are persisted and restored. The restatement itself is deliberately not persisted, so a new connection always has to restate.

### Contradictory confirmation

The confirm branch read only the city and the count. "confirm Delhi 15 Friday" against a Tuesday draft committed Tuesday because the weekday was ignored, and "confirm Delhi 15 no wait" committed because the retraction was ignored. Fix: a stated weekday that differs from the draft is applied as a correction, and any retraction word inside the confirmation (`no`, `wait`, `stop`, `cancel`, `never`, `actually`, `change`, `but`, `hold`, `rewind`) forces a fresh readback instead of a commit.

Verified through the runtime over the WebSocket SDK with `echo=true`:

| Utterance | Agent reply | Committed |
|---|---|---|
| "book two seats to delly on tuesday" | readback plus restatement request | no |
| "confirm Delaware two" | restatement request | no |
| "confirm Delhi two Friday" | readback for Friday | no |
| "confirm Delhi two no wait" | readback for Friday | no |
| "confirm Delhi two" | booked, reference issued | yes |

The gate is wired through `Session`, the `/session` query string (`echo`, default true) and the playground toggle "Restate city and count".