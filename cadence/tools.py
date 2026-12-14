"""Schema-declared tools with authorization and idempotency gates.

Sprint B generalises the reservation safeguards from :mod:`cadence.booking`
to schema-declared tools.  The module contains:

- ``Tool``: a name, description, JSON Schema arguments, sensitivity flag,
  per-call timeout, async handler and optional readback/reconcile callbacks.
- ``validate``: a small validator for the JSON Schema subset used here
  (object, string, integer, number, boolean, enum, required, minimum, maximum,
  additionalProperties=false).  No external dependency.
- ``ToolExecutor``: validates before anything runs, persists idempotency
  keys in SQLite, gates sensitive tools on a readback receipt plus a
  confirmation bound to the exact argument hash, supports cancellation of
  uncommitted calls, reports timeouts as uncertain and reconciles them by key.
- Three offline sandbox domains backed by SQLite fakes only: travel booking,
  commerce orders and cloud resource deletion.

Nothing here calls a network or an external API.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

__all__ = [
    "AuthorizationError",
    "CloudSandbox",
    "CommerceSandbox",
    "Fault",
    "Outcome",
    "Readback",
    "Sandbox",
    "Tool",
    "ToolError",
    "ToolExecutor",
    "TravelSandbox",
    "UnknownTool",
    "ValidationError",
    "canonical_json",
    "validate",
]


class ToolError(Exception):
    """Base error for tool declaration, validation and execution."""


class UnknownTool(ToolError):
    """Raised when a tool name is not registered."""


class ValidationError(ToolError, ValueError):
    """Raised when arguments do not satisfy the tool schema."""


class AuthorizationError(ToolError, PermissionError):
    """Raised when a sensitive tool lacks a valid confirmation."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash(text: str) -> str:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).hexdigest()


def canonical_json(value: Any) -> str:
    """Stable JSON encoding used for argument hashes and idempotency keys."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    return left == right


def _type_ok(expected: str, value: Any) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if expected == "boolean":
        return isinstance(value, bool)
    raise ValidationError(f"unsupported schema type {expected!r}")


def _validate(schema: dict[str, Any], value: Any, path: str) -> None:
    expected = schema.get("type")
    if expected is not None:
        if expected not in {"object", "string", "integer", "number", "boolean"}:
            raise ValidationError(f"{path}: unsupported schema type {expected!r}")
        if not _type_ok(expected, value):
            raise ValidationError(f"{path}: expected {expected}")
    if "enum" in schema:
        enum = schema["enum"]
        if not isinstance(enum, list):
            raise ValidationError(f"{path}: schema enum must be a list")
        if not any(_json_equal(value, item) for item in enum):
            raise ValidationError(f"{path}: value {value!r} is not in enum")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise ValidationError(f"{path}: {value!r} is below minimum {schema['minimum']!r}")
        if "maximum" in schema and value > schema["maximum"]:
            raise ValidationError(f"{path}: {value!r} is above maximum {schema['maximum']!r}")
    if expected == "object":
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ValidationError(f"{path}: schema properties must be an object")
        required = schema.get("required", [])
        for name in required:
            if name not in value:
                raise ValidationError(f"{path}: missing required property {name!r}")
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in properties:
                    raise ValidationError(f"{path}: unexpected property {name!r}")
        for name, item in value.items():
            if not isinstance(name, str):
                raise ValidationError(f"{path}: property names must be strings")
            if name in properties:
                _validate(properties[name], item, f"{path}.{name}")


def validate(schema: dict[str, Any], arguments: Any) -> dict[str, Any]:
    """Validate arguments against the supported JSON Schema subset."""
    if not isinstance(schema, dict):
        raise ValidationError("$: schema must be an object")
    if not isinstance(arguments, dict):
        raise ValidationError("$: expected object")
    _validate(schema, arguments, "$")
    return dict(arguments)


@dataclass(frozen=True)
class Tool:
    """A declarative tool with a JSON-Schema argument contract."""

    name: str
    description: str
    schema: dict[str, Any]
    handler: Callable[[dict[str, Any], str], Awaitable[Any]]
    sensitive: bool = False
    timeout: float = 5.0
    readback: Callable[[dict[str, Any]], str] | None = None
    reconcile: Callable[[str], Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("tool name must be a non-empty str")
        if not isinstance(self.description, str):
            raise TypeError("tool description must be a str")
        if not isinstance(self.schema, dict):
            raise TypeError("tool schema must be a dict")
        if not callable(self.handler):
            raise TypeError("tool handler must be callable")
        if not isinstance(self.sensitive, bool):
            raise TypeError("tool sensitive must be a bool")
        if (
            not isinstance(self.timeout, (int, float))
            or isinstance(self.timeout, bool)
            or self.timeout <= 0
        ):
            raise ValueError("tool timeout must be positive")
        if self.readback is not None and not callable(self.readback):
            raise TypeError("tool readback must be callable")
        if self.reconcile is not None and not callable(self.reconcile):
            raise TypeError("tool reconcile must be callable")


@dataclass(frozen=True)
class Outcome:
    status: str
    key: str
    result: Any = None
    error: str | None = None
    reconciled: bool = False
    duplicate: bool = False


@dataclass(frozen=True)
class Readback:
    readback_id: str
    argument_hash: str
    text: str


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_call (
    key             TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    tool            TEXT NOT NULL,
    argument_hash   TEXT NOT NULL,
    arguments       TEXT NOT NULL,
    status          TEXT NOT NULL,
    result          TEXT,
    error           TEXT,
    reconciled      INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS readback (
    readback_id     TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    tool            TEXT NOT NULL,
    argument_hash   TEXT NOT NULL,
    seq             INTEGER NOT NULL,
    status          TEXT NOT NULL,
    confirmation_id TEXT,
    text            TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
"""


_RETRYABLE = ("failed", "cancelled", "not_committed")


class ToolExecutor:
    """Async executor with validation, confirmation and idempotency gates."""

    def __init__(self, db_path: str = ":memory:", tools: list[Tool] | tuple[Tool, ...] = ()):
        if not isinstance(db_path, str) or not db_path.strip():
            raise ValueError("db_path must be a non-empty str")
        self._conn: sqlite3.Connection | None = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.executescript(_SCHEMA)
            # A call still marked running belongs to a process that died. It may
            # or may not have committed, so it must be reconciled, not retried.
            self._conn.execute(
                "UPDATE tool_call SET status = 'uncertain', "
                "error = 'process ended during the call' WHERE status = 'running'"
            )
        self._tools: dict[str, Tool] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._inflight: dict[str, asyncio.Task[Any]] = {}
        self._cancelling: set[str] = set()
        for tool in tools:
            self.register(tool)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> ToolExecutor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def register(self, tool: Tool) -> None:
        if not isinstance(tool, Tool):
            raise TypeError("register expects a Tool")
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def _require_tool(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise UnknownTool(f"unknown tool: {name}") from exc

    def _require_session(self, session_id: str) -> str:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a non-empty str")
        return session_id.strip()

    def _invalidate(self, session_id: str) -> int:
        now = _now()
        with self._conn:
            cur = self._conn.execute(
                "UPDATE readback SET status = 'invalidated', updated_at = ? "
                "WHERE session_id = ? AND status IN ('open', 'played', 'confirmed')",
                (now, session_id),
            )
        return int(cur.rowcount)

    def request_readback(
        self, tool_name: str, arguments: dict[str, Any], *, session_id: str = "default"
    ) -> Readback:
        tool = self._require_tool(tool_name)
        session = self._require_session(session_id)
        clean = validate(tool.schema, arguments)
        canonical = canonical_json(clean)
        arg_hash = _hash(canonical)
        now = _now()
        with self._conn:
            self._conn.execute(
                "UPDATE readback SET status = 'invalidated', updated_at = ? "
                "WHERE session_id = ? AND status IN ('open', 'played', 'confirmed')",
                (now, session),
            )
            row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) AS m FROM readback WHERE session_id = ?",
                (session,),
            ).fetchone()
            seq = int(row["m"]) + 1
            readback_id = _hash(f"{session}\x1f{tool.name}\x1f{arg_hash}\x1f{seq}")
            text = (
                tool.readback(clean)
                if tool.readback is not None
                else f"{tool.name} {canonical}"
            )
            self._conn.execute(
                "INSERT INTO readback (readback_id, session_id, tool, argument_hash, seq, "
                "status, text, created_at, updated_at) VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?)",
                (readback_id, session, tool.name, arg_hash, seq, text, now, now),
            )
        return Readback(readback_id=readback_id, argument_hash=arg_hash, text=text)

    def playback_receipt(self, readback_id: str) -> bool:
        """Record that the caller heard the exact readback."""
        if not isinstance(readback_id, str) or not readback_id:
            return False
        with self._conn:
            cur = self._conn.execute(
                "UPDATE readback SET status = 'played', updated_at = ? "
                "WHERE readback_id = ? AND status = 'open'",
                (_now(), readback_id),
            )
        return int(cur.rowcount) == 1

    def confirm(self, readback_id: str) -> str | None:
        """Bind a confirmation to a played readback and its argument hash."""
        if not isinstance(readback_id, str) or not readback_id:
            return None
        row = self._conn.execute(
            "SELECT * FROM readback WHERE readback_id = ?", (readback_id,)
        ).fetchone()
        if row is None or row["status"] != "played":
            return None
        confirmation_id = _hash(
            f"confirm\x1f{row['readback_id']}\x1f{row['argument_hash']}"
        )
        with self._conn:
            cur = self._conn.execute(
                "UPDATE readback SET status = 'confirmed', confirmation_id = ?, "
                "updated_at = ? WHERE readback_id = ? AND status = 'played'",
                (confirmation_id, _now(), readback_id),
            )
        if int(cur.rowcount) != 1:
            return None
        return confirmation_id

    def interrupt(self, session_id: str) -> int:
        """Invalidate open, played and confirmed readbacks for a session."""
        return self._invalidate(self._require_session(session_id))

    def cancel(self, session_id: str) -> int:
        """Cancel running uncommitted calls and invalidate pending authorization."""
        session = self._require_session(session_id)
        self._invalidate(session)
        rows = self._conn.execute(
            "SELECT key FROM tool_call WHERE session_id = ? AND status = 'running'",
            (session,),
        ).fetchall()
        count = 0
        for row in rows:
            key = str(row["key"])
            task = self._inflight.get(key)
            if task is not None and not task.done():
                self._cancelling.add(key)
                task.cancel()
                count += 1
        return count

    def _authorize(
        self, tool: Tool, session_id: str, arg_hash: str, confirmation: str | None
    ) -> None:
        if not confirmation:
            raise AuthorizationError(
                f"{tool.name} is sensitive and needs a confirmation after a playback receipt"
            )
        row = self._conn.execute(
            "SELECT * FROM readback WHERE confirmation_id = ?", (confirmation,)
        ).fetchone()
        if row is None:
            raise AuthorizationError("unknown confirmation")
        if row["status"] != "confirmed":
            raise AuthorizationError(f"confirmation is {row['status']}, not valid")
        if row["session_id"] != session_id or row["tool"] != tool.name:
            raise AuthorizationError("confirmation is for another session or tool")
        if row["argument_hash"] != arg_hash:
            raise AuthorizationError("confirmation is bound to different arguments")

    def _get_call(self, key: str) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT * FROM tool_call WHERE key = ?", (key,)
        ).fetchone()

    def get_call(self, key: str) -> dict[str, Any] | None:
        row = self._get_call(key)
        if row is None:
            return None
        result = json.loads(row["result"]) if row["result"] is not None else None
        return {
            "key": row["key"],
            "session_id": row["session_id"],
            "tool": row["tool"],
            "argument_hash": row["argument_hash"],
            "arguments": json.loads(row["arguments"]),
            "status": row["status"],
            "result": result,
            "error": row["error"],
            "reconciled": bool(row["reconciled"]),
        }

    def _outcome(self, row: sqlite3.Row, *, duplicate: bool = False) -> Outcome:
        result = json.loads(row["result"]) if row["result"] is not None else None
        return Outcome(
            status=str(row["status"]),
            key=str(row["key"]),
            result=result,
            error=row["error"],
            reconciled=bool(row["reconciled"]),
            duplicate=duplicate,
        )

    def _update_call(
        self,
        key: str,
        status: str,
        *,
        result: Any = None,
        error: str | None = None,
        reconciled: bool = False,
    ) -> None:
        result_json = canonical_json(result) if result is not None else None
        with self._conn:
            self._conn.execute(
                "UPDATE tool_call SET status = ?, result = ?, error = ?, "
                "reconciled = ?, updated_at = ? WHERE key = ?",
                (status, result_json, error, int(reconciled), _now(), key),
            )

    async def _lookup(self, tool: Tool, key: str) -> tuple[bool, Any]:
        """Return (known, result). Unknown means the outcome cannot be checked."""
        if tool.reconcile is None:
            return False, None
        try:
            value = tool.reconcile(key)
            if inspect.isawaitable(value):
                value = await value
        except Exception:  # noqa: BLE001 - a broken lookup proves nothing
            return False, None
        return True, value

    async def _settle(self, tool: Tool, key: str, absent: str, error: str) -> Outcome:
        """Record what really happened after a call that did not return."""
        known, found = await self._lookup(tool, key)
        if found is not None:
            self._update_call(key, "committed", result=found, reconciled=True)
        else:
            self._update_call(key, absent if known else "uncertain", error=error)
        return self._outcome(self._get_call(key))

    async def _invoke(
        self, handler: Callable[[dict[str, Any], str], Awaitable[Any]], arguments: dict[str, Any], key: str
    ) -> Any:
        value = handler(arguments, key)
        if inspect.isawaitable(value):
            value = await value
        return value

    async def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        session_id: str = "default",
        confirmation: str | None = None,
    ) -> Outcome:
        tool = self._require_tool(tool_name)
        session = self._require_session(session_id)
        clean = validate(tool.schema, arguments)
        canonical = canonical_json(clean)
        arg_hash = _hash(canonical)
        key = _hash(f"{session}\x1f{tool.name}\x1f{canonical}")
        lock = self._locks.setdefault(key, asyncio.Lock())
        async with lock:
            existing = self._get_call(key)
            status = str(existing["status"]) if existing is not None else None
            # Calls proven not to have committed may run again, under the same
            # key and, if sensitive, only with a fresh confirmation.
            if status is not None and status not in _RETRYABLE:
                return self._outcome(existing, duplicate=status == "committed")
            if tool.sensitive:
                self._authorize(tool, session, arg_hash, confirmation)
            now = _now()
            with self._conn:
                self._conn.execute("DELETE FROM tool_call WHERE key = ?", (key,))
                self._conn.execute(
                    "INSERT INTO tool_call (key, session_id, tool, argument_hash, "
                    "arguments, status, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, 'running', ?, ?)",
                    (key, session, tool.name, arg_hash, canonical, now, now),
                )
                if tool.sensitive and confirmation:
                    self._conn.execute(
                        "UPDATE readback SET status = 'consumed', updated_at = ? "
                        "WHERE confirmation_id = ? AND status = 'confirmed'",
                        (now, confirmation),
                    )
            task = asyncio.current_task()
            if task is not None:
                self._inflight[key] = task
            try:
                result = await asyncio.wait_for(
                    self._invoke(tool.handler, dict(clean), key), timeout=tool.timeout
                )
            except asyncio.TimeoutError:
                self._update_call(key, "uncertain", error=f"timeout after {tool.timeout}s")
                return self._outcome(self._get_call(key))
            except asyncio.CancelledError:
                outcome = await self._settle(
                    tool, key, "cancelled", "cancelled before commit"
                )
                if key not in self._cancelling:
                    raise  # cancelled from outside, not by self.cancel()
                return outcome
            except Exception as exc:  # noqa: BLE001 - record arbitrary handler failure
                return await self._settle(
                    tool, key, "failed", f"{type(exc).__name__}: {exc}"
                )
            else:
                self._update_call(key, "committed", result=result)
                return self._outcome(self._get_call(key))
            finally:
                self._cancelling.discard(key)
                if task is not None and self._inflight.get(key) is task:
                    del self._inflight[key]

    async def reconcile(self, key: str) -> Outcome:
        """Resolve an uncertain call by idempotency key, never by retrying it."""
        row = self._get_call(key)
        if row is None:
            raise KeyError(f"unknown call key: {key}")
        status = str(row["status"])
        if status != "uncertain":
            return self._outcome(row)
        tool = self._require_tool(str(row["tool"]))
        known, found = await self._lookup(tool, key)
        if found is not None:
            self._update_call(key, "committed", result=found, reconciled=True)
        elif known:
            self._update_call(
                key,
                "not_committed",
                error="timeout reconciled: no commit found",
                reconciled=True,
            )
        return self._outcome(self._get_call(key))


@dataclass(frozen=True)
class Fault:
    """Deterministic fault mode injected into a sandbox commit."""

    mode: str = "none"

    def __post_init__(self) -> None:
        if self.mode not in {"none", "error_before", "hang_before", "hang_after"}:
            raise ValueError(f"unknown fault mode: {self.mode!r}")


class Sandbox:
    """SQLite-backed fake side-effect store keyed by idempotency key."""

    domain = "sandbox"

    def __init__(self, db_path: str = ":memory:", fault: str = "none"):
        if not isinstance(db_path, str) or not db_path.strip():
            raise ValueError("db_path must be a non-empty str")
        fault_mode = fault.mode if isinstance(fault, Fault) else fault
        if fault_mode not in {"none", "error_before", "hang_before", "hang_after"}:
            raise ValueError(f"unknown fault mode: {fault_mode!r}")
        self.fault = str(fault_mode)
        self.entered = asyncio.Event()
        self._conn: sqlite3.Connection | None = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS sandbox_commit ("
                "key TEXT PRIMARY KEY, payload TEXT NOT NULL, "
                "result TEXT NOT NULL, created_at TEXT NOT NULL)"
            )

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def count(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS n FROM sandbox_commit"
        ).fetchone()
        return int(row["n"])

    def reconcile(self, key: str) -> Any:
        row = self._conn.execute(
            "SELECT result FROM sandbox_commit WHERE key = ?", (key,)
        ).fetchone()
        return json.loads(row["result"]) if row is not None else None

    def rows(self) -> list[dict[str, Any]]:
        return [
            {
                "key": row["key"],
                "payload": json.loads(row["payload"]),
                "result": json.loads(row["result"]),
            }
            for row in self._conn.execute(
                "SELECT key, payload, result FROM sandbox_commit ORDER BY key"
            )
        ]

    def _store(self, key: str, payload: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        with self._conn:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO sandbox_commit (key, payload, result, created_at) "
                "VALUES (?, ?, ?, ?)",
                (key, canonical_json(payload), canonical_json(result), _now()),
            )
        if int(cur.rowcount) == 0:
            return self.reconcile(key)
        return result

    async def _commit(
        self, key: str, payload: dict[str, Any], result: dict[str, Any]
    ) -> dict[str, Any]:
        if self.fault == "error_before":
            raise RuntimeError("injected failure before commit")
        if self.fault in {"hang_before", "hang_after"}:
            self.entered.set()
        if self.fault == "hang_before":
            await asyncio.Event().wait()
        stored = self._store(key, payload, result)
        if self.fault == "hang_after":
            await asyncio.Event().wait()
        return stored


TRAVEL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "destination": {
            "type": "string",
            "enum": ["Delhi", "Mumbai", "Chennai", "Goa", "Pune"],
        },
        "day": {
            "type": "string",
            "enum": [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ],
        },
        "passengers": {"type": "integer", "minimum": 1, "maximum": 99},
    },
    "required": ["destination", "day", "passengers"],
    "additionalProperties": False,
}


class TravelSandbox(Sandbox):
    """Offline travel reservation fake."""

    domain = "travel"

    async def book(self, arguments: dict[str, Any], key: str) -> dict[str, Any]:
        result = {
            "reference": "TRV-" + key[:8].upper(),
            "destination": arguments["destination"],
            "day": arguments["day"],
            "passengers": arguments["passengers"],
        }
        return await self._commit(key, arguments, result)

    def tool(self, *, timeout: float = 5.0) -> Tool:
        return Tool(
            name="travel.book",
            description="Book seats to a destination on a day.",
            schema=TRAVEL_SCHEMA,
            handler=self.book,
            sensitive=True,
            timeout=timeout,
            readback=lambda a: (
                f"Book {a['passengers']} seats to {a['destination']} on {a['day']}."
            ),
            reconcile=self.reconcile,
        )


COMMERCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "sku": {"type": "string", "enum": ["desk-lamp", "notebook", "usb-c-cable"]},
        "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
        "address": {"type": "string", "enum": ["home", "office"]},
    },
    "required": ["sku", "quantity", "address"],
    "additionalProperties": False,
}


class CommerceSandbox(Sandbox):
    """Offline commerce order fake."""

    domain = "commerce"

    async def order(self, arguments: dict[str, Any], key: str) -> dict[str, Any]:
        result = {
            "order_id": "ORD-" + key[:8].upper(),
            "sku": arguments["sku"],
            "quantity": arguments["quantity"],
            "address": arguments["address"],
        }
        return await self._commit(key, arguments, result)

    def tool(self, *, timeout: float = 5.0) -> Tool:
        return Tool(
            name="commerce.order",
            description="Place an order for a SKU and quantity.",
            schema=COMMERCE_SCHEMA,
            handler=self.order,
            sensitive=True,
            timeout=timeout,
            readback=lambda a: (
                f"Order {a['quantity']} of {a['sku']} to {a['address']}."
            ),
            reconcile=self.reconcile,
        )


CLOUD_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "resource_id": {"type": "string"},
        "region": {"type": "string", "enum": ["asia-south1", "eu-west1", "us-east1"]},
    },
    "required": ["resource_id", "region"],
    "additionalProperties": False,
}


class CloudSandbox(Sandbox):
    """Offline cloud resource deletion fake."""

    domain = "cloud"

    async def delete_resource(
        self, arguments: dict[str, Any], key: str
    ) -> dict[str, Any]:
        result = {
            "resource_id": arguments["resource_id"],
            "region": arguments["region"],
            "status": "deleted",
            "operation_id": "DEL-" + key[:8].upper(),
        }
        return await self._commit(key, arguments, result)

    def tool(self, *, timeout: float = 5.0) -> Tool:
        return Tool(
            name="cloud.delete_resource",
            description="Delete one cloud resource in a region.",
            schema=CLOUD_SCHEMA,
            handler=self.delete_resource,
            sensitive=True,
            timeout=timeout,
            readback=lambda a: (
                f"Delete resource {a['resource_id']} in {a['region']}."
            ),
            reconcile=self.reconcile,
        )
