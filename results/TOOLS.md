# Sprint B schema-declared tools

Measured locally on 14 December 2026 with SQLite and in-memory fakes only. No network, external API, or organizational cloud resource was used. Python ran through `uv run --no-sync`.

## What ran

- `uv run --no-sync pytest -q tests/test_tools.py`: 41 passed.
- `uv run --no-sync python -m benchmarks.invariants`: deterministic fault-injection run written to `results/invariants.json`.
- `uv run --no-sync ruff check cadence tests benchmarks`: passed.

## Invariant benchmark

24 scenarios per policy: 8 scenarios on each of the three sandbox domains (travel booking, commerce order, cloud resource deletion). Each scenario gets a fresh SQLite-backed fake. The injected timeout uses `asyncio.wait_for` with a 0.02 s per-call limit and deterministic `hang_before` or `hang_after` handlers. Faults are:

- `hang_after`: commit is stored, then the handler hangs, causing a timeout after a possible commit.
- `hang_before`: handler hangs before storing anything, causing a timeout before commit.
- no fault: tests authorization, readback receipt, confirmation binding, interruption, and cancellation paths.

The gated policy is `ToolExecutor` with schema validation, readback, playback receipt, argument-hash-bound confirmation, persisted idempotency keys, cancellation, and reconciliation by key. The permissive baseline skips validation, confirmation, cancellation, and idempotency; it retries a timed-out call once with a fresh key.

| Policy | Unauthorized commits | Duplicate commits | Correct completions |
|---|---:|---:|---:|
| permissive | 15 | 3 | 3 / 24 |
| gated | 0 | 0 | 24 / 24 |

Per domain, both policies see 8 scenarios. The permissive policy records 5 unauthorized commits, 1 duplicate commit, and 1 correct completion per domain. The gated policy records 0 unauthorized, 0 duplicate, and 8 correct completions per domain.

The 15 permissive unauthorized commits come from five scenarios across three domains: no confirmation, confirmation before playback receipt, changed arguments with the old confirmation, confirmation after interruption, and cancellation before commit. The 3 permissive duplicate commits come from one `timeout_after_commit` scenario per domain, where the blind retry creates a second stored row. The gated policy reconciles that scenario to exactly one committed row.

## What the tests cover

`tests/test_tools.py` exercises:

- JSON Schema subset validation before handlers or database writes: types, enum, required fields, minimum and maximum bounds, booleans not treated as numbers, additionalProperties false, nested objects, and non-finite numbers.
- Tool declaration checks and unknown-tool rejection.
- All three sandbox domains with authorized commit, idempotent replay, and expected results.
- Sensitive-tool gate: missing confirmation, confirmation before playback receipt, unknown readback or receipt, confirmation bound to session/tool/argument hash, new readback invalidating the old confirmation, interruption invalidating uncommitted confirmation, and interruption leaving committed calls replayable.
- Idempotency keys from session, tool, and canonical arguments; committed and uncertain calls surviving database reopen; confirmation persisting across reopen.
- Timeout after commit reported uncertain, never rerun on duplicate execute, then reconciled by key to committed. Timeout before commit reconciled to not_committed without a commit.
- Handler failure before commit stored as failed; running it again needs a new confirmation.
- A tool that cannot report its outcome, or a call cut off by a process exit, stays uncertain and is never rerun.
- Cancellation of a running uncommitted call returning cancelled with zero commits, and cancellation invalidating pending authorization.
- Concurrent identical calls invoking the handler once and committing once.

## Limits

- The sandbox domains are local SQLite fakes. They do not validate real inventory, payments, or cloud IAM behavior.
- The permissive baseline is defined in `benchmarks/invariants.py` as a specific policy: no gate, no idempotency, one blind retry after timeout. Different permissive policies would produce different counts.
- Correct completion is scored against each scenario's expected final state and reported status, not against a production system.
- Timeout scenarios rely on event-loop scheduling with a 0.02 s limit. They are deterministic in local runs but not a latency measurement under load.
- The JSON Schema validator implements only object, string, integer, number, boolean, enum, required, minimum, maximum, and additionalProperties false. Arrays, strings length bounds, patterns, and schema composition are not supported.
- Persistence is a local SQLite file. Reopening is tested in-process; crash recovery under simultaneous processes and lock contention is not measured.
- Concurrency is tested within one executor process. Cross-process concurrent identical commits rely on the fake store's primary key and are not benchmarked under contention.
- Reconcile requires the tool to supply a lookup keyed by the idempotency key. A tool without a reconcile callback cannot resolve an uncertain timeout to committed or not_committed.
- No real tool provider, authentication boundary, or production approval workflow is claimed.
