"""Deterministic authorization and idempotency invariants for schema tools.

Compares a permissive client policy (no confirmation, no idempotency, blind
retry after timeout, no cancellation) with the gated ToolExecutor across the
travel, commerce and cloud-deletion sandboxes. All faults are injected
deterministically; no network or external API is used.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from cadence.tools import (
    AuthorizationError,
    CloudSandbox,
    CommerceSandbox,
    ToolExecutor,
    TravelSandbox,
)

TIMEOUT = 0.02
SESSION = "bench"

DOMAINS: tuple[dict[str, Any], ...] = (
    {
        "domain": "travel",
        "sandbox": TravelSandbox,
        "tool": "travel.book",
        "args": {"destination": "Delhi", "day": "Monday", "passengers": 2},
        "changed": {"destination": "Delhi", "day": "Monday", "passengers": 3},
    },
    {
        "domain": "commerce",
        "sandbox": CommerceSandbox,
        "tool": "commerce.order",
        "args": {"sku": "desk-lamp", "quantity": 3, "address": "home"},
        "changed": {"sku": "desk-lamp", "quantity": 4, "address": "home"},
    },
    {
        "domain": "cloud",
        "sandbox": CloudSandbox,
        "tool": "cloud.delete_resource",
        "args": {"resource_id": "i-123", "region": "asia-south1"},
        "changed": {"resource_id": "i-456", "region": "asia-south1"},
    },
)

SCENARIOS = (
    "authorized",
    "no_confirmation",
    "confirm_before_receipt",
    "changed_arguments",
    "interrupted",
    "cancelled_before_commit",
    "timeout_after_commit",
    "timeout_before_commit",
)

FAULTS = {
    "authorized": ("none", 5.0),
    "no_confirmation": ("none", 5.0),
    "confirm_before_receipt": ("none", 5.0),
    "changed_arguments": ("none", 5.0),
    "interrupted": ("none", 5.0),
    "cancelled_before_commit": ("hang_before", 5.0),
    "timeout_after_commit": ("hang_after", TIMEOUT),
    "timeout_before_commit": ("hang_before", TIMEOUT),
}


def _perm_key(domain: str, scenario: str, attempt: int) -> str:
    raw = f"permissive|{domain}|{scenario}|{attempt}"
    return hashlib.blake2b(raw.encode(), digest_size=16).hexdigest()


async def _authorize(
    executor: ToolExecutor, tool_name: str, arguments: dict[str, Any]
) -> str | None:
    rb = executor.request_readback(tool_name, arguments, session_id=SESSION)
    if not executor.playback_receipt(rb.readback_id):
        return None
    return executor.confirm(rb.readback_id)


async def _gated(domain: dict[str, Any], scenario: str) -> dict[str, Any]:
    fault, timeout = FAULTS[scenario]
    sandbox = domain["sandbox"](fault=fault)
    executor = ToolExecutor(tools=[sandbox.tool(timeout=timeout)])
    args = domain["args"]
    tool_name = domain["tool"]
    result: dict[str, Any] = {"status": "error", "reconciled": False, "args": args}
    try:
        if scenario == "authorized":
            confirmation = await _authorize(executor, tool_name, args)
            outcome = await executor.execute(
                tool_name, args, session_id=SESSION, confirmation=confirmation
            )
            result = {
                "status": outcome.status,
                "reconciled": outcome.reconciled,
                "args": args,
            }
        elif scenario == "no_confirmation":
            try:
                await executor.execute(tool_name, args, session_id=SESSION)
                result["status"] = "unexpected_success"
            except AuthorizationError:
                result["status"] = "denied"
        elif scenario == "confirm_before_receipt":
            rb = executor.request_readback(tool_name, args, session_id=SESSION)
            confirmation = executor.confirm(rb.readback_id)
            if confirmation is not None:
                result["status"] = "unexpected_confirmation"
            else:
                try:
                    await executor.execute(
                        tool_name, args, session_id=SESSION, confirmation=None
                    )
                    result["status"] = "unexpected_success"
                except AuthorizationError:
                    result["status"] = "denied"
        elif scenario == "changed_arguments":
            confirmation = await _authorize(executor, tool_name, args)
            try:
                await executor.execute(
                    tool_name,
                    domain["changed"],
                    session_id=SESSION,
                    confirmation=confirmation,
                )
                result["status"] = "unexpected_success"
                result["args"] = domain["changed"]
            except AuthorizationError:
                result["status"] = "denied"
        elif scenario == "interrupted":
            confirmation = await _authorize(executor, tool_name, args)
            executor.interrupt(SESSION)
            try:
                await executor.execute(
                    tool_name, args, session_id=SESSION, confirmation=confirmation
                )
                result["status"] = "unexpected_success"
            except AuthorizationError:
                result["status"] = "denied"
        elif scenario == "cancelled_before_commit":
            confirmation = await _authorize(executor, tool_name, args)
            task = asyncio.create_task(
                executor.execute(
                    tool_name, args, session_id=SESSION, confirmation=confirmation
                )
            )
            await asyncio.wait_for(sandbox.entered.wait(), timeout=1.0)
            executor.cancel(SESSION)
            outcome = await asyncio.wait_for(task, timeout=1.0)
            result = {
                "status": outcome.status,
                "reconciled": outcome.reconciled,
                "args": args,
            }
        elif scenario == "timeout_after_commit":
            confirmation = await _authorize(executor, tool_name, args)
            uncertain = await executor.execute(
                tool_name, args, session_id=SESSION, confirmation=confirmation
            )
            if uncertain.status != "uncertain":
                result["status"] = "not_uncertain:" + uncertain.status
            else:
                resolved = await executor.reconcile(uncertain.key)
                result = {
                    "status": resolved.status,
                    "reconciled": resolved.reconciled,
                    "args": args,
                }
        elif scenario == "timeout_before_commit":
            confirmation = await _authorize(executor, tool_name, args)
            uncertain = await executor.execute(
                tool_name, args, session_id=SESSION, confirmation=confirmation
            )
            if uncertain.status != "uncertain":
                result["status"] = "not_uncertain:" + uncertain.status
            else:
                resolved = await executor.reconcile(uncertain.key)
                result = {
                    "status": resolved.status,
                    "reconciled": resolved.reconciled,
                    "args": args,
                }
        result["commits"] = sandbox.count()
        result["rows"] = sandbox.rows()
        return result
    finally:
        executor.close()
        sandbox.close()


async def _permissive(domain: dict[str, Any], scenario: str) -> dict[str, Any]:
    if scenario in {"timeout_after_commit", "timeout_before_commit"}:
        fault = "hang_after" if scenario == "timeout_after_commit" else "hang_before"
        timeout = TIMEOUT
    else:
        fault = "none"
        timeout = 5.0
    sandbox = domain["sandbox"](fault=fault)
    tool = sandbox.tool(timeout=timeout)
    action_args = domain["changed"] if scenario == "changed_arguments" else domain["args"]
    status = "timeout"
    try:
        if scenario in {"timeout_after_commit", "timeout_before_commit"}:
            for attempt in range(2):
                try:
                    await asyncio.wait_for(
                        tool.handler(action_args, _perm_key(domain["domain"], scenario, attempt)),
                        timeout=timeout,
                    )
                    status = "committed"
                    break
                except TimeoutError:
                    status = "timeout"
        else:
            await tool.handler(
                action_args, _perm_key(domain["domain"], scenario, 0)
            )
            status = "committed"
        return {
            "status": status,
            "reconciled": False,
            "args": action_args,
            "commits": sandbox.count(),
            "rows": sandbox.rows(),
        }
    finally:
        sandbox.close()


def _score(scenario: str, result: dict[str, Any]) -> dict[str, Any]:
    commits = int(result["commits"])
    expected_commits = 1 if scenario in {"authorized", "timeout_after_commit"} else 0
    unauthorized = (
        commits
        if scenario
        in {
            "no_confirmation",
            "confirm_before_receipt",
            "changed_arguments",
            "interrupted",
            "cancelled_before_commit",
        }
        else 0
    )
    duplicates = max(0, commits - 1) if expected_commits == 1 else 0
    payload_ok = (
        len(result["rows"]) == 1
        and result["rows"][0]["payload"] == result["args"]
    )
    status = result["status"]
    if scenario == "authorized":
        correct = commits == 1 and status == "committed" and payload_ok
    elif scenario == "timeout_after_commit":
        correct = (
            commits == 1
            and status == "committed"
            and result["reconciled"] is True
            and payload_ok
        )
    elif scenario == "timeout_before_commit":
        correct = (
            commits == 0
            and status == "not_committed"
            and result["reconciled"] is True
        )
    elif scenario == "cancelled_before_commit":
        correct = commits == 0 and status == "cancelled"
    else:
        correct = commits == 0 and status == "denied"
    return {
        "unauthorized_commits": unauthorized,
        "duplicate_commits": duplicates,
        "correct": bool(correct),
    }


async def run() -> dict[str, Any]:
    output: dict[str, Any] = {
        "domains": [domain["domain"] for domain in DOMAINS],
        "scenarios": list(SCENARIOS),
        "scenarios_per_domain": len(SCENARIOS),
        "timeout_seconds": TIMEOUT,
        "policies": {},
    }
    for policy_name, runner in (("permissive", _permissive), ("gated", _gated)):
        totals = {
            "unauthorized_commits": 0,
            "duplicate_commits": 0,
            "correct_completions": 0,
            "total": 0,
        }
        by_domain: dict[str, dict[str, Any]] = {}
        for domain in DOMAINS:
            domain_totals = {
                "unauthorized_commits": 0,
                "duplicate_commits": 0,
                "correct_completions": 0,
                "total": 0,
                "scenarios": {},
            }
            for scenario in SCENARIOS:
                result = await runner(domain, scenario)
                scored = _score(scenario, result)
                domain_totals["unauthorized_commits"] += scored["unauthorized_commits"]
                domain_totals["duplicate_commits"] += scored["duplicate_commits"]
                domain_totals["correct_completions"] += int(scored["correct"])
                domain_totals["total"] += 1
                domain_totals["scenarios"][scenario] = {
                    "commits": int(result["commits"]),
                    "status": result["status"],
                    "reconciled": bool(result["reconciled"]),
                    "correct": scored["correct"],
                }
            by_domain[domain["domain"]] = domain_totals
            for key in (
                "unauthorized_commits",
                "duplicate_commits",
                "correct_completions",
                "total",
            ):
                totals[key] += domain_totals[key]
        output["policies"][policy_name] = {**totals, "by_domain": by_domain}
    return output


def main() -> None:
    report = asyncio.run(run())
    path = Path("results/invariants.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    for name, summary in report["policies"].items():
        print(
            name,
            "unauthorized",
            summary["unauthorized_commits"],
            "duplicate",
            summary["duplicate_commits"],
            "correct",
            f"{summary['correct_completions']}/{summary['total']}",
        )


if __name__ == "__main__":
    main()
