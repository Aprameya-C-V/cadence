"""Tests for cadence.tools."""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import replace
from typing import Any

import pytest

from cadence.tools import (
    AuthorizationError,
    CloudSandbox,
    CommerceSandbox,
    Tool,
    ToolExecutor,
    TravelSandbox,
    UnknownTool,
    ValidationError,
    canonical_json,
    validate,
)

TRAVEL_ARGS = {"destination": "Delhi", "day": "Monday", "passengers": 2}
COMMERCE_ARGS = {"sku": "desk-lamp", "quantity": 3, "address": "home"}
CLOUD_ARGS = {"resource_id": "i-123", "region": "asia-south1"}


async def _authorize(
    executor: ToolExecutor,
    tool_name: str,
    arguments: dict[str, Any],
    session_id: str = "s1",
) -> str:
    rb = executor.request_readback(tool_name, arguments, session_id=session_id)
    assert executor.playback_receipt(rb.readback_id) is True
    confirmation = executor.confirm(rb.readback_id)
    assert confirmation is not None
    return confirmation


def _raw_tool(
    sandbox: TravelSandbox, timeout: float = 5.0, calls: list[int] | None = None
) -> Tool:
    tool = sandbox.tool(timeout=timeout)
    if calls is None:
        return tool

    async def handler(arguments: dict[str, Any], key: str) -> dict[str, Any]:
        calls.append(1)
        return await sandbox.book(arguments, key)

    return replace(tool, handler=handler)


class TestDeclarationAndValidation:
    def test_tool_declaration_rejects_bad_fields(self):
        async def handler(args, key):
            return {}

        schema = {"type": "object", "properties": {}, "required": []}
        with pytest.raises(ValueError):
            Tool("", "desc", schema, handler)
        with pytest.raises(TypeError):
            Tool("x", "desc", schema, "not-callable")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            Tool("x", "desc", schema, handler, timeout=0)
        with pytest.raises(ValueError):
            Tool("x", "desc", schema, handler, timeout=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            Tool("x", "desc", schema, handler, sensitive="yes")  # type: ignore[arg-type]

    def test_validator_accepts_valid_arguments(self):
        clean = validate(TravelSandbox().tool().schema, TRAVEL_ARGS)
        assert clean == TRAVEL_ARGS

    @pytest.mark.parametrize(
        "arguments",
        [
            {"destination": "Delhi", "day": "Monday"},
            {"destination": "Delhi", "day": "Monday", "passengers": 2, "extra": 1},
            {"destination": "Paris", "day": "Monday", "passengers": 2},
            {"destination": "Delhi", "day": "Monday", "passengers": 0},
            {"destination": "Delhi", "day": "Monday", "passengers": 100},
            {"destination": "Delhi", "day": "Monday", "passengers": "2"},
            {"destination": "Delhi", "day": "Monday", "passengers": True},
            {"destination": 5, "day": "Monday", "passengers": 2},
        ],
    )
    def test_validator_rejects_invalid_arguments(self, arguments):
        with pytest.raises(ValidationError):
            validate(TravelSandbox().tool().schema, arguments)

    def test_validator_nested_object_number_boolean_and_nan(self):
        schema = {
            "type": "object",
            "properties": {
                "nested": {
                    "type": "object",
                    "properties": {
                        "n": {"type": "number", "minimum": 0.5, "maximum": 2.5},
                        "flag": {"type": "boolean"},
                    },
                    "required": ["n"],
                    "additionalProperties": False,
                }
            },
            "required": ["nested"],
            "additionalProperties": False,
        }
        assert validate(schema, {"nested": {"n": 1.5, "flag": False}})
        with pytest.raises(ValidationError):
            validate(schema, {"nested": {"n": 0.1}})
        with pytest.raises(ValidationError):
            validate(schema, {"nested": {"n": 1, "flag": 1}})
        with pytest.raises(ValidationError):
            validate(schema, {"nested": {"n": float("nan")}})
        with pytest.raises(ValidationError):
            validate(schema, {"nested": {"n": 1, "other": 1}})
        with pytest.raises(ValidationError):
            validate(schema, [])
        with pytest.raises(ValidationError):
            validate({"type": "array"}, [])

    def test_enum_distinguishes_bool_from_int(self):
        schema = {
            "type": "object",
            "properties": {"value": {"type": "integer", "enum": [1]}},
            "required": ["value"],
        }
        assert validate(schema, {"value": 1}) == {"value": 1}
        with pytest.raises(ValidationError):
            validate(schema, {"value": True})

    def test_canonical_json_is_order_independent(self):
        assert canonical_json({"b": 1, "a": 2}) == canonical_json({"a": 2, "b": 1})


class TestValidationBeforeAnythingRuns:
    @pytest.mark.asyncio
    async def test_invalid_arguments_do_not_call_handler_or_write_db(self, tmp_path):
        db = tmp_path / "calls.db"
        sandbox = TravelSandbox()
        calls: list[int] = []
        executor = ToolExecutor(db_path=str(db), tools=[_raw_tool(sandbox, calls=calls)])
        try:
            with pytest.raises(ValidationError):
                await executor.execute(
                    "travel.book",
                    {"destination": "Delhi", "day": "Monday", "passengers": 0},
                    session_id="s1",
                    confirmation="anything",
                )
            assert calls == []
            assert sandbox.count() == 0
            with sqlite3.connect(db) as conn:
                (count,) = conn.execute("SELECT COUNT(*) FROM tool_call").fetchone()
            assert count == 0
            with sqlite3.connect(db) as conn:
                (readbacks,) = conn.execute("SELECT COUNT(*) FROM readback").fetchone()
            assert readbacks == 0
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_unknown_tool_is_rejected(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            with pytest.raises(UnknownTool):
                await executor.execute("missing.tool", {}, session_id="s1")
        finally:
            executor.close()
            sandbox.close()


class TestConfirmedExecutionAndDomains:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("sandbox_cls", "tool_name", "arguments", "result_key", "prefix"),
        [
            (TravelSandbox, "travel.book", TRAVEL_ARGS, "reference", "TRV-"),
            (CommerceSandbox, "commerce.order", COMMERCE_ARGS, "order_id", "ORD-"),
            (
                CloudSandbox,
                "cloud.delete_resource",
                CLOUD_ARGS,
                "operation_id",
                "DEL-",
            ),
        ],
    )
    async def test_each_sandbox_domain_commits_once_when_authorized(
        self, sandbox_cls, tool_name, arguments, result_key, prefix
    ):
        sandbox = sandbox_cls()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            confirmation = await _authorize(executor, tool_name, arguments)
            outcome = await executor.execute(
                tool_name, arguments, session_id="s1", confirmation=confirmation
            )
            assert outcome.status == "committed"
            assert outcome.duplicate is False
            assert str(outcome.result[result_key]).startswith(prefix)
            assert sandbox.count() == 1
            for key, value in arguments.items():
                assert outcome.result[key] == value
            replay = await executor.execute(
                tool_name, arguments, session_id="s1", confirmation=confirmation
            )
            assert replay.status == "committed"
            assert replay.duplicate is True
            assert replay.result == outcome.result
            assert sandbox.count() == 1
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_readback_uses_tool_text(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            rb = executor.request_readback("travel.book", TRAVEL_ARGS, session_id="s1")
            assert rb.text == "Book 2 seats to Delhi on Monday."
            assert rb.argument_hash
        finally:
            executor.close()
            sandbox.close()


class TestSensitiveGate:
    @pytest.mark.asyncio
    async def test_sensitive_tool_requires_confirmation(self):
        sandbox = TravelSandbox()
        calls: list[int] = []
        executor = ToolExecutor(tools=[_raw_tool(sandbox, calls=calls)])
        try:
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", TRAVEL_ARGS, session_id="s1"
                )
            assert calls == []
            assert sandbox.count() == 0
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_confirmation_before_playback_receipt_is_refused(self):
        sandbox = TravelSandbox()
        calls: list[int] = []
        executor = ToolExecutor(tools=[_raw_tool(sandbox, calls=calls)])
        try:
            rb = executor.request_readback(
                "travel.book", TRAVEL_ARGS, session_id="s1"
            )
            assert executor.confirm(rb.readback_id) is None
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", TRAVEL_ARGS, session_id="s1"
                )
            assert calls == []
            assert sandbox.count() == 0
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_unknown_readback_and_receipt_replay_fail(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            assert executor.playback_receipt("missing") is False
            assert executor.confirm("missing") is None
            rb = executor.request_readback(
                "travel.book", TRAVEL_ARGS, session_id="s1"
            )
            assert executor.playback_receipt(rb.readback_id) is True
            assert executor.playback_receipt(rb.readback_id) is False
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_confirmation_bound_to_exact_argument_hash(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            confirmation = await _authorize(
                executor, "travel.book", TRAVEL_ARGS, session_id="s1"
            )
            changed = {**TRAVEL_ARGS, "passengers": 3}
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", changed, session_id="s1", confirmation=confirmation
                )
            assert sandbox.count() == 0
            outcome = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert outcome.status == "committed"
            assert sandbox.count() == 1
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_confirmation_bound_to_session_and_tool(self):
        sandbox = TravelSandbox()
        commerce = CommerceSandbox()
        executor = ToolExecutor(tools=[sandbox.tool(), commerce.tool()])
        try:
            confirmation = await _authorize(
                executor, "travel.book", TRAVEL_ARGS, session_id="s1"
            )
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", TRAVEL_ARGS, session_id="other", confirmation=confirmation
                )
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "commerce.order", COMMERCE_ARGS, session_id="s1", confirmation=confirmation
                )
            assert sandbox.count() == 0
            assert commerce.count() == 0
        finally:
            executor.close()
            sandbox.close()
            commerce.close()

    @pytest.mark.asyncio
    async def test_new_readback_invalidates_old_confirmation(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            rb1 = executor.request_readback(
                "travel.book", TRAVEL_ARGS, session_id="s1"
            )
            assert executor.playback_receipt(rb1.readback_id) is True
            old_confirmation = executor.confirm(rb1.readback_id)
            assert old_confirmation is not None
            rb2 = executor.request_readback(
                "travel.book", {**TRAVEL_ARGS, "passengers": 4}, session_id="s1"
            )
            assert executor.playback_receipt(rb1.readback_id) is False
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book",
                    TRAVEL_ARGS,
                    session_id="s1",
                    confirmation=old_confirmation,
                )
            assert executor.playback_receipt(rb2.readback_id) is True
            new_confirmation = executor.confirm(rb2.readback_id)
            assert new_confirmation is not None
            outcome = await executor.execute(
                "travel.book",
                {**TRAVEL_ARGS, "passengers": 4},
                session_id="s1",
                confirmation=new_confirmation,
            )
            assert outcome.status == "committed"
            assert sandbox.count() == 1
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_interruption_invalidates_uncommitted_confirmation(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            confirmation = await _authorize(
                executor, "travel.book", TRAVEL_ARGS, session_id="s1"
            )
            assert executor.interrupt("s1") == 1
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
                )
            assert sandbox.count() == 0
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_interruption_does_not_invalidate_committed_call(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            confirmation = await _authorize(
                executor, "travel.book", TRAVEL_ARGS, session_id="s1"
            )
            first = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert first.status == "committed"
            executor.interrupt("s1")
            replay = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert replay.status == "committed"
            assert replay.duplicate is True
            assert sandbox.count() == 1
        finally:
            executor.close()
            sandbox.close()


class TestIdempotencyAndPersistence:
    @pytest.mark.asyncio
    async def test_key_depends_on_session_tool_and_canonical_arguments(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            conf1 = await _authorize(
                executor, "travel.book", TRAVEL_ARGS, session_id="s1"
            )
            first = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=conf1
            )
            reordered = {
                "passengers": TRAVEL_ARGS["passengers"],
                "day": TRAVEL_ARGS["day"],
                "destination": TRAVEL_ARGS["destination"],
            }
            replay = await executor.execute(
                "travel.book", reordered, session_id="s1", confirmation=conf1
            )
            assert replay.key == first.key
            assert replay.duplicate is True
            conf2 = await _authorize(
                executor, "travel.book", TRAVEL_ARGS, session_id="s2"
            )
            other_session = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s2", confirmation=conf2
            )
            assert other_session.key != first.key
            assert sandbox.count() == 2
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_committed_call_survives_database_reopen(self, tmp_path):
        executor_db = str(tmp_path / "executor.db")
        domain_db = str(tmp_path / "domain.db")
        sandbox = TravelSandbox(domain_db)
        calls: list[int] = []
        executor = ToolExecutor(db_path=executor_db, tools=[_raw_tool(sandbox, calls=calls)])
        confirmation = await _authorize(executor, "travel.book", TRAVEL_ARGS)
        first = await executor.execute(
            "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
        )
        assert first.status == "committed"
        assert len(calls) == 1
        executor.close()
        sandbox.close()

        reopened_sandbox = TravelSandbox(domain_db)
        reopened_calls: list[int] = []
        reopened = ToolExecutor(
            db_path=executor_db,
            tools=[_raw_tool(reopened_sandbox, calls=reopened_calls)],
        )
        try:
            replay = await reopened.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert replay.status == "committed"
            assert replay.duplicate is True
            assert replay.result == first.result
            assert reopened_calls == []
            assert reopened_sandbox.count() == 1
        finally:
            reopened.close()
            reopened_sandbox.close()

    @pytest.mark.asyncio
    async def test_confirmation_survives_reopen(self, tmp_path):
        executor_db = str(tmp_path / "executor.db")
        domain_db = str(tmp_path / "domain.db")
        sandbox = TravelSandbox(domain_db)
        executor = ToolExecutor(db_path=executor_db, tools=[sandbox.tool()])
        confirmation = await _authorize(executor, "travel.book", TRAVEL_ARGS)
        executor.close()
        sandbox.close()

        reopened_sandbox = TravelSandbox(domain_db)
        reopened = ToolExecutor(
            db_path=executor_db, tools=[reopened_sandbox.tool()]
        )
        try:
            outcome = await reopened.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert outcome.status == "committed"
            assert reopened_sandbox.count() == 1
        finally:
            reopened.close()
            reopened_sandbox.close()

    @pytest.mark.asyncio
    async def test_uncertain_call_survives_reopen_and_reconciles(self, tmp_path):
        executor_db = str(tmp_path / "executor.db")
        domain_db = str(tmp_path / "domain.db")
        sandbox = TravelSandbox(domain_db, fault="hang_after")
        calls: list[int] = []
        tool = _raw_tool(sandbox, timeout=0.02, calls=calls)
        executor = ToolExecutor(db_path=executor_db, tools=[tool])
        confirmation = await _authorize(executor, "travel.book", TRAVEL_ARGS)
        uncertain = await executor.execute(
            "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
        )
        assert uncertain.status == "uncertain"
        key = uncertain.key
        assert sandbox.count() == 1
        executor.close()
        sandbox.close()

        reopened_sandbox = TravelSandbox(domain_db, fault="hang_after")
        reopened_calls: list[int] = []
        reopened = ToolExecutor(
            db_path=executor_db,
            tools=[_raw_tool(reopened_sandbox, timeout=0.02, calls=reopened_calls)],
        )
        try:
            replay = await reopened.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert replay.status == "uncertain"
            assert replay.key == key
            assert reopened_calls == []
            resolved = await reopened.reconcile(key)
            assert resolved.status == "committed"
            assert resolved.reconciled is True
            assert resolved.result["destination"] == "Delhi"
            assert reopened_sandbox.count() == 1
        finally:
            reopened.close()
            reopened_sandbox.close()


class TestTimeoutAndReconciliation:
    @pytest.mark.asyncio
    async def test_timeout_after_commit_is_uncertain_then_reconciled_by_key(self):
        sandbox = TravelSandbox(fault="hang_after")
        calls: list[int] = []
        executor = ToolExecutor(tools=[_raw_tool(sandbox, timeout=0.02, calls=calls)])
        try:
            confirmation = await _authorize(executor, "travel.book", TRAVEL_ARGS)
            first = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert first.status == "uncertain"
            assert first.error is not None and "timeout" in first.error
            assert first.reconciled is False
            assert len(calls) == 1
            assert sandbox.count() == 1
            replay = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert replay.status == "uncertain"
            assert replay.key == first.key
            assert len(calls) == 1
            assert sandbox.count() == 1
            resolved = await executor.reconcile(first.key)
            assert resolved.status == "committed"
            assert resolved.reconciled is True
            assert resolved.result["reference"].startswith("TRV-")
            assert len(calls) == 1
            assert sandbox.count() == 1
            final = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert final.status == "committed"
            assert final.duplicate is True
            assert final.result == resolved.result
            assert sandbox.count() == 1
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_timeout_before_commit_reconciles_without_commit(self):
        sandbox = TravelSandbox(fault="hang_before")
        calls: list[int] = []
        executor = ToolExecutor(tools=[_raw_tool(sandbox, timeout=0.02, calls=calls)])
        try:
            confirmation = await _authorize(executor, "travel.book", TRAVEL_ARGS)
            outcome = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert outcome.status == "uncertain"
            assert sandbox.count() == 0
            resolved = await executor.reconcile(outcome.key)
            assert resolved.status == "not_committed"
            assert resolved.reconciled is True
            assert sandbox.count() == 0
            # The spent confirmation cannot authorize a second attempt.
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
                )
            assert len(calls) == 1
            assert sandbox.count() == 0
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_reconcile_unknown_key_raises(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            with pytest.raises(KeyError):
                await executor.reconcile("missing-key")
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_handler_failure_before_commit_needs_a_new_confirmation(self):
        sandbox = TravelSandbox(fault="error_before")
        calls: list[int] = []
        executor = ToolExecutor(tools=[_raw_tool(sandbox, calls=calls)])
        try:
            confirmation = await _authorize(executor, "travel.book", TRAVEL_ARGS)
            outcome = await executor.execute(
                "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
            )
            assert outcome.status == "failed"
            assert outcome.error is not None and "injected failure" in outcome.error
            assert sandbox.count() == 0
            assert len(calls) == 1
            # The spent confirmation cannot authorize a second attempt.
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
                )
            assert len(calls) == 1
        finally:
            executor.close()
            sandbox.close()


class TestCancellationAndConcurrency:
    @pytest.mark.asyncio
    async def test_cancel_session_cancels_uncommitted_call(self):
        sandbox = TravelSandbox(fault="hang_before")
        calls: list[int] = []
        executor = ToolExecutor(
            tools=[_raw_tool(sandbox, timeout=5.0, calls=calls)]
        )
        try:
            confirmation = await _authorize(executor, "travel.book", TRAVEL_ARGS)
            task = asyncio.create_task(
                executor.execute(
                    "travel.book",
                    TRAVEL_ARGS,
                    session_id="s1",
                    confirmation=confirmation,
                )
            )
            await asyncio.wait_for(sandbox.entered.wait(), timeout=1.0)
            assert executor.cancel("s1") == 1
            outcome = await asyncio.wait_for(task, timeout=1.0)
            assert outcome.status == "cancelled"
            assert sandbox.count() == 0
            assert len(calls) == 1
            stored = executor.get_call(outcome.key)
            assert stored is not None and stored["status"] == "cancelled"
            # The spent confirmation cannot authorize a second attempt.
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
                )
            assert len(calls) == 1
            assert sandbox.count() == 0
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_cancel_invalidates_pending_authorization(self):
        sandbox = TravelSandbox()
        executor = ToolExecutor(tools=[sandbox.tool()])
        try:
            confirmation = await _authorize(executor, "travel.book", TRAVEL_ARGS)
            assert executor.cancel("s1") == 0
            with pytest.raises(AuthorizationError):
                await executor.execute(
                    "travel.book", TRAVEL_ARGS, session_id="s1", confirmation=confirmation
                )
            assert sandbox.count() == 0
        finally:
            executor.close()
            sandbox.close()

    @pytest.mark.asyncio
    async def test_concurrent_identical_calls_commit_once(self):
        calls: list[int] = []
        entered = asyncio.Event()
        release = asyncio.Event()

        async def handler(arguments, key):
            calls.append(1)
            entered.set()
            await release.wait()
            return {"value": arguments["value"], "key": key}

        tool = Tool(
            name="test.concurrent",
            description="Concurrency fixture.",
            schema={
                "type": "object",
                "properties": {"value": {"type": "integer", "minimum": 0}},
                "required": ["value"],
                "additionalProperties": False,
            },
            handler=handler,
        )
        executor = ToolExecutor(tools=[tool])
        try:
            first = asyncio.create_task(
                executor.execute(
                    "test.concurrent", {"value": 7}, session_id="s1"
                )
            )
            await asyncio.wait_for(entered.wait(), timeout=1.0)
            second = asyncio.create_task(
                executor.execute(
                    "test.concurrent", {"value": 7}, session_id="s1"
                )
            )
            await asyncio.sleep(0)
            release.set()
            outcomes = await asyncio.wait_for(
                asyncio.gather(first, second), timeout=1.0
            )
            assert len(calls) == 1
            assert [o.status for o in outcomes] == ["committed", "committed"]
            assert outcomes[0].key == outcomes[1].key
            assert outcomes[0].result == outcomes[1].result
            assert outcomes[0].duplicate is False
            assert outcomes[1].duplicate is True
        finally:
            executor.close()


ECHO_SCHEMA = {"type": "object", "properties": {}, "additionalProperties": False}


def test_failed_call_can_run_again_but_commits_once(tmp_path):
    calls = []

    async def flaky(arguments, key):
        calls.append(key)
        if len(calls) == 1:
            raise RuntimeError("down")
        return {"ok": True}

    tool = Tool("t", "d", ECHO_SCHEMA, flaky, reconcile=lambda key: None)

    async def run():
        with ToolExecutor(str(tmp_path / "a.db"), [tool]) as executor:
            return [(await executor.execute("t", {})).status for _ in range(3)]

    assert asyncio.run(run()) == ["failed", "committed", "committed"]
    assert len(calls) == 2


def test_error_without_reconcile_stays_uncertain(tmp_path):
    calls = []

    async def broken(arguments, key):
        calls.append(key)
        raise RuntimeError("connection lost")

    tool = Tool("t", "d", ECHO_SCHEMA, broken)

    async def run():
        with ToolExecutor(str(tmp_path / "a.db"), [tool]) as executor:
            first = await executor.execute("t", {})
            again = await executor.execute("t", {})
            settled = await executor.reconcile(first.key)
            return first.status, again.status, settled.status

    assert asyncio.run(run()) == ("uncertain",) * 3
    assert len(calls) == 1


def test_call_interrupted_by_a_crash_reopens_as_uncertain(tmp_path):
    path = str(tmp_path / "a.db")

    async def hang(arguments, key):
        await asyncio.Event().wait()

    async def run():
        first = ToolExecutor(path, [Tool("t", "d", ECHO_SCHEMA, hang)])
        task = asyncio.create_task(first.execute("t", {}))
        await asyncio.sleep(0)
        second = ToolExecutor(path, [Tool("t", "d", ECHO_SCHEMA, hang)])
        status = (await second.execute("t", {})).status
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        second.close()
        first.close()
        return status

    assert asyncio.run(run()) == "uncertain"
