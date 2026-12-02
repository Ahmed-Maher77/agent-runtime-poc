"""Tests for S12-P2/P3 HITL calibration, pause/resume persistence, Slack notifier, and batching."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import fakeredis.aioredis
import httpx
import pytest

from agent_runtime.hitl import (
    ApprovalAuditLog,
    ApprovalPriorityQueue,
    ApprovalRequest,
    ApprovalWorkflowManager,
    LowPriorityBatcher,
    PausedRunState,
    Priority,
    SlackNotifier,
    calibrate_threshold,
    load_historical_samples,
)


def test_confidence_threshold_calibration_on_historical_set() -> None:
    dataset_path = Path(__file__).resolve().parents[1] / "data" / "historical_confidence.json"
    samples = load_historical_samples(dataset_path)
    result = calibrate_threshold(samples, fn_cost=5.0, fp_cost=1.0, min_error_recall=0.85)
    c = result.confusion
    assert c.tp + c.fp + c.fn + c.tn == len(samples) == 100
    assert c.recall >= 0.85
    assert 0.50 <= result.threshold <= 0.85


async def test_pause_persist_and_resume_across_manager_restart(tmp_path: Path) -> None:
    redis_client = fakeredis.aioredis.FakeRedis()
    captured_slack: list[dict[str, str]] = []

    def slack_handler(request: httpx.Request) -> httpx.Response:
        captured_slack.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, text="ok")

    audit_path = tmp_path / "approval_audit.jsonl"
    notifier = SlackNotifier(
        webhook_url="https://hooks.slack.test/services/T0/B0/X",
        transport=httpx.MockTransport(slack_handler),
    )

    mgr1 = ApprovalWorkflowManager(
        redis_client,
        threshold=0.75,
        notifier=notifier,
        audit_log=ApprovalAuditLog(audit_path),
    )

    # Low confidence pauses & persists state to Redis
    paused = await mgr1.evaluate_or_pause(
        tenant_id="acme",
        session_id="sess-99",
        correlation_id="corr-hitl-1",
        action="scale_redis_cluster",
        summary="Scale checkout Redis shard count from 3 to 6",
        confidence=0.61,
        priority=Priority.HIGH,
        payload={"target_shards": 6},
    )
    assert paused.status == "paused"
    assert paused.approval_id is not None
    assert len(captured_slack) == 1
    assert "HIGH" in captured_slack[0]["text"]

    # Simulate process restart with a fresh ApprovalWorkflowManager reading from Redis
    mgr2 = ApprovalWorkflowManager(
        redis_client,
        threshold=0.75,
        notifier=SlackNotifier(webhook_url=""),  # unset URL is graceful no-op
        audit_log=ApprovalAuditLog(audit_path),
    )
    resumed = await mgr2.handle_decision(
        paused.approval_id,
        decision="approved",
        approver_id="sre-oncall@example.com",
        comment="Verified headroom in cluster",
    )
    assert resumed.status == "completed"
    assert resumed.approver_id == "sre-oncall@example.com"
    assert resumed.resumed_at is not None
    assert resumed.result is not None
    assert resumed.result["executed_action"] == "scale_redis_cluster"

    # Rejection path
    paused_reject = await mgr2.evaluate_or_pause(
        tenant_id="acme",
        session_id="sess-100",
        correlation_id="corr-hitl-2",
        action="drop_staging_cache",
        summary="Flush staging cache during business hours",
        confidence=0.45,
        priority=Priority.NORMAL,
    )
    assert paused_reject.approval_id is not None
    rejected = await mgr2.handle_decision(
        paused_reject.approval_id,
        decision="rejected",
        approver_id="lead-eng@example.com",
        comment="Wait for maintenance window",
    )
    assert rejected.status == "rejected"

    audit_lines = [
        json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(audit_lines) == 2
    assert audit_lines[0]["approver_id"] == "sre-oncall@example.com"
    assert audit_lines[0]["decision"] == "approved"
    assert audit_lines[1]["decision"] == "rejected"
    await redis_client.aclose()


async def test_priority_queue_ordering_and_low_priority_batching() -> None:
    pq = ApprovalPriorityQueue()
    pq.push(
        ApprovalRequest(
            run_id="r1",
            tenant_id="t",
            action="a1",
            summary="s",
            confidence=0.4,
            priority=Priority.LOW,
        )
    )
    pq.push(
        ApprovalRequest(
            run_id="r2",
            tenant_id="t",
            action="a2",
            summary="s",
            confidence=0.4,
            priority=Priority.CRITICAL,
        )
    )
    pq.push(
        ApprovalRequest(
            run_id="r3",
            tenant_id="t",
            action="a3",
            summary="s",
            confidence=0.4,
            priority=Priority.NORMAL,
        )
    )
    pq.push(
        ApprovalRequest(
            run_id="r4",
            tenant_id="t",
            action="a4",
            summary="s",
            confidence=0.4,
            priority=Priority.HIGH,
        )
    )

    order = [item.priority for item in pq.list_ordered()]
    assert order == [Priority.CRITICAL, Priority.HIGH, Priority.NORMAL, Priority.LOW]

    sent_payloads: list[dict[str, str]] = []

    def slack_handler(request: httpx.Request) -> httpx.Response:
        sent_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, text="ok")

    redis_client = fakeredis.aioredis.FakeRedis()
    mgr = ApprovalWorkflowManager(
        redis_client,
        threshold=0.75,
        notifier=SlackNotifier(
            webhook_url="https://hooks.slack.test/services/T0/B0/X",
            transport=httpx.MockTransport(slack_handler),
        ),
        low_batcher=LowPriorityBatcher(batch_size=3, batch_window_seconds=300.0),
    )

    # First 2 LOW-priority escalations are buffered (0 Slack notifications sent)
    for i in range(2):
        await mgr.evaluate_or_pause(
            tenant_id="acme",
            session_id=f"s-{i}",
            correlation_id=f"c-{i}",
            action=f"low_action_{i}",
            summary="Routine tag cleanup",
            confidence=0.60,
            priority=Priority.LOW,
        )
    assert len(sent_payloads) == 0

    # 3rd LOW-priority escalation triggers 1 consolidated Slack digest
    await mgr.evaluate_or_pause(
        tenant_id="acme",
        session_id="s-2",
        correlation_id="c-2",
        action="low_action_2",
        summary="Routine tag cleanup",
        confidence=0.60,
        priority=Priority.LOW,
    )
    assert len(sent_payloads) == 1
    assert "LOW-PRIORITY DIGEST" in sent_payloads[0]["text"]
    assert "3 pending approvals" in sent_payloads[0]["text"]
    await redis_client.aclose()


async def test_concurrent_decisions_execute_action_once() -> None:
    redis_client = fakeredis.aioredis.FakeRedis()
    executions: list[str] = []

    async def slow_executor(state: PausedRunState) -> dict[str, Any]:
        executions.append(state.run_id)
        await asyncio.sleep(0.05)
        return {"executed_action": state.action}

    mgr = ApprovalWorkflowManager(redis_client, threshold=0.75, executor=slow_executor)
    paused = await mgr.evaluate_or_pause(
        tenant_id="acme",
        session_id="sess-race",
        correlation_id="corr-race",
        action="restart_primary",
        summary="Restart primary",
        confidence=0.4,
    )
    assert paused.approval_id is not None

    results = await asyncio.gather(
        mgr.handle_decision(paused.approval_id, decision="approved", approver_id="alice"),
        mgr.handle_decision(paused.approval_id, decision="approved", approver_id="bob"),
        return_exceptions=True,
    )
    successes = [r for r in results if isinstance(r, PausedRunState)]
    conflicts = [r for r in results if isinstance(r, ValueError)]
    assert len(executions) == 1
    assert len(successes) == 1
    assert len(conflicts) == 1
    assert len(mgr.audit_log.list_entries()) == 1

    # A later decision (including a conflicting reject) is also refused.
    with pytest.raises(ValueError):
        await mgr.handle_decision(paused.approval_id, decision="rejected", approver_id="carol")
    assert len(executions) == 1
    await redis_client.aclose()


async def test_failed_executor_releases_claim_for_retry() -> None:
    redis_client = fakeredis.aioredis.FakeRedis()
    calls = 0

    async def flaky_executor(state: PausedRunState) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("downstream unavailable")
        return {"executed_action": state.action}

    mgr = ApprovalWorkflowManager(redis_client, threshold=0.75, executor=flaky_executor)
    paused = await mgr.evaluate_or_pause(
        tenant_id="acme",
        session_id="sess-retry",
        correlation_id="corr-retry",
        action="restart_primary",
        summary="Restart primary",
        confidence=0.4,
    )
    assert paused.approval_id is not None
    with pytest.raises(RuntimeError):
        await mgr.handle_decision(paused.approval_id, decision="approved", approver_id="alice")
    retried = await mgr.handle_decision(
        paused.approval_id, decision="approved", approver_id="alice"
    )
    assert retried.status == "completed"
    assert calls == 2
    await redis_client.aclose()
