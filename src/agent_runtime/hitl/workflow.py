"""Pause-and-resume HITL approval workflow backed by Redis persistence."""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field
from redis.asyncio import Redis

from agent_runtime.hitl.audit import ApprovalAuditEntry, ApprovalAuditLog
from agent_runtime.hitl.notifier import NotificationResult, SlackNotifier
from agent_runtime.hitl.queue import (
    ApprovalBatchDigest,
    ApprovalPriorityQueue,
    ApprovalRequest,
    LowPriorityBatcher,
    Priority,
)


class PausedRunState(BaseModel):
    """Serializable agent run state persisted across pause and human resume."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    approval_id: str | None = None
    tenant_id: str
    session_id: str
    correlation_id: str
    action: str
    summary: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)
    priority: Priority = Priority.NORMAL
    status: Literal["paused", "approved", "rejected", "completed"] = "paused"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    resumed_at: datetime | None = None
    approver_id: str | None = None
    decision_comment: str = ""
    result: dict[str, Any] | None = None


ResumeExecutor = Callable[[PausedRunState], Awaitable[dict[str, Any]]]


async def _default_executor(state: PausedRunState) -> dict[str, Any]:
    return {
        "executed_action": state.action,
        "tenant_id": state.tenant_id,
        "payload": state.payload,
        "status": "executed",
    }


class ApprovalWorkflowManager:
    """Coordinates confidence escalation, Redis pause/resume, priority queue, and audit logging."""

    def __init__(
        self,
        redis_client: Redis[Any],
        *,
        threshold: float = 0.75,
        notifier: SlackNotifier | None = None,
        audit_log: ApprovalAuditLog | None = None,
        priority_queue: ApprovalPriorityQueue | None = None,
        low_batcher: LowPriorityBatcher | None = None,
        executor: ResumeExecutor | None = None,
        state_ttl_seconds: int = 86400,
    ) -> None:
        self.redis = redis_client
        self.threshold = threshold
        self.notifier = notifier or SlackNotifier()
        self.audit_log = audit_log or ApprovalAuditLog()
        self.priority_queue = priority_queue or ApprovalPriorityQueue()
        self.low_batcher = low_batcher or LowPriorityBatcher()
        self.executor = executor or _default_executor
        self.state_ttl_seconds = state_ttl_seconds
        self.notifications: list[NotificationResult] = []
        self.dispatched_digests: list[ApprovalBatchDigest] = []

    @staticmethod
    def run_key(run_id: str) -> str:
        return f"hitl:run:{run_id}"

    @staticmethod
    def approval_index_key(approval_id: str) -> str:
        return f"hitl:approval:{approval_id}"

    @staticmethod
    def decided_key(approval_id: str) -> str:
        return f"hitl:decided:{approval_id}"

    async def _save_state(self, state: PausedRunState) -> None:
        await self.redis.set(
            self.run_key(state.run_id),
            state.model_dump_json(),
            ex=self.state_ttl_seconds,
        )
        if state.approval_id:
            await self.redis.set(
                self.approval_index_key(state.approval_id),
                state.run_id,
                ex=self.state_ttl_seconds,
            )

    async def get_run(self, run_id: str) -> PausedRunState | None:
        raw = await self.redis.get(self.run_key(run_id))
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return PausedRunState.model_validate_json(raw)

    async def get_run_by_approval(self, approval_id: str) -> PausedRunState | None:
        run_id_raw = await self.redis.get(self.approval_index_key(approval_id))
        if run_id_raw is None:
            return None
        run_id = run_id_raw.decode("utf-8") if isinstance(run_id_raw, bytes) else str(run_id_raw)
        return await self.get_run(run_id)

    async def evaluate_or_pause(
        self,
        *,
        tenant_id: str,
        session_id: str,
        correlation_id: str,
        action: str,
        summary: str,
        confidence: float,
        priority: Priority = Priority.NORMAL,
        payload: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> PausedRunState:
        """Execute immediately if confidence >= threshold; otherwise pause, persist, and notify."""
        resolved_run_id = run_id or uuid.uuid4().hex[:12]
        if confidence >= self.threshold:
            state = PausedRunState(
                run_id=resolved_run_id,
                tenant_id=tenant_id,
                session_id=session_id,
                correlation_id=correlation_id,
                action=action,
                summary=summary,
                payload=dict(payload or {}),
                confidence=confidence,
                priority=priority,
                status="completed",
            )
            state.result = await self.executor(state)
            state.resumed_at = datetime.now(UTC)
            await self._save_state(state)
            return state

        req = ApprovalRequest(
            run_id=resolved_run_id,
            tenant_id=tenant_id,
            action=action,
            summary=summary,
            confidence=confidence,
            priority=priority,
        )
        state = PausedRunState(
            run_id=resolved_run_id,
            approval_id=req.approval_id,
            tenant_id=tenant_id,
            session_id=session_id,
            correlation_id=correlation_id,
            action=action,
            summary=summary,
            payload=dict(payload or {}),
            confidence=confidence,
            priority=priority,
            status="paused",
        )
        await self._save_state(state)
        self.priority_queue.push(req)

        if priority == Priority.LOW:
            digest = self.low_batcher.add(req)
            if digest is not None:
                self.dispatched_digests.append(digest)
                self.notifications.append(await self.notifier.notify_batch_digest(digest))
        else:
            self.notifications.append(await self.notifier.notify_approval(req))

        return state

    async def flush_low_priority_batch(self) -> ApprovalBatchDigest | None:
        """Manually flush buffered LOW-priority requests into one Slack digest."""
        digest = self.low_batcher.flush()
        if digest is None:
            return None
        self.dispatched_digests.append(digest)
        self.notifications.append(await self.notifier.notify_batch_digest(digest))
        return digest

    async def handle_decision(
        self,
        approval_id: str,
        *,
        decision: Literal["approved", "rejected"],
        approver_id: str,
        comment: str = "",
    ) -> PausedRunState:
        """Resume or reject a persisted paused run and record an approval audit entry.

        The decision is claimed atomically (`SET hitl:decided:{approval_id} NX`) before the
        executor runs, so concurrent decisions cannot execute the action twice; the loser gets
        a `ValueError` (HTTP 409). If the executor fails the claim is released so the approval
        can be retried.
        """
        state = await self.get_run_by_approval(approval_id)
        if state is None:
            raise KeyError(f"Unknown approval_id: {approval_id}")
        if state.status != "paused":
            raise ValueError(f"Run {state.run_id} is already in status={state.status!r}")

        claimed = await self.redis.set(
            self.decided_key(approval_id), decision, nx=True, ex=self.state_ttl_seconds
        )
        if not claimed:
            raise ValueError(f"Approval {approval_id} is already being decided or was decided")

        try:
            # Re-read after winning the claim so we act on the freshest persisted state.
            fresh = await self.get_run_by_approval(approval_id)
            if fresh is None or fresh.status != "paused":
                raise ValueError(f"Run {state.run_id} is already decided")
            state = fresh

            decided_at = datetime.now(UTC)
            state.approver_id = approver_id
            state.decision_comment = comment
            state.resumed_at = decided_at

            if decision == "approved":
                state.result = await self.executor(state)
                state.status = "completed"
            else:
                state.result = {
                    "status": "rejected",
                    "reason": comment or "Rejected by human reviewer",
                }
                state.status = "rejected"

            await self._save_state(state)
            self.priority_queue.remove(approval_id)
        except BaseException:
            await self.redis.delete(self.decided_key(approval_id))
            raise
        self.audit_log.record(
            ApprovalAuditEntry(
                approval_id=approval_id,
                run_id=state.run_id,
                tenant_id=state.tenant_id,
                action=state.action,
                priority=state.priority.value,
                confidence=state.confidence,
                decision=decision,
                approver_id=approver_id,
                comment=comment,
                requested_at=state.created_at,
                decided_at=decided_at,
            )
        )
        return state
