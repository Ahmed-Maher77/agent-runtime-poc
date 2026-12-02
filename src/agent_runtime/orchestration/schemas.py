"""Pydantic handoff, routing, consensus, and orchestration result schemas."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class HandoffEnvelope(BaseModel):
    """Typed handoff contract passed between Supervisor and specialist workers."""

    handoff_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    correlation_id: str
    source_agent: str
    target_agent: str
    task: str
    payload: dict[str, Any] = Field(default_factory=dict)
    step: int = Field(ge=1)
    parent_handoff_id: str | None = None
    trace_context: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WorkerResult(BaseModel):
    """Typed response returned by a specialist worker."""

    agent: str
    status: Literal["ok", "needs_revision", "failed", "escalated"]
    output: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    next_agent: str | None = None
    revision_notes: str | None = None
    error: str | None = None
    handoff_id: str


class RoutingDecision(BaseModel):
    """Structured routing decision emitted by Supervisor LLM router."""

    target_agent: str
    reason: str
    subtask: str


class Vote(BaseModel):
    """Individual voter outcome in a consensus round."""

    voter: str
    choice: str
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = ""


class ConsensusDecision(BaseModel):
    """Aggregated quorum-aware consensus outcome."""

    decision: str
    votes: list[Vote] = Field(default_factory=list)
    failed_voters: dict[str, str] = Field(default_factory=dict)
    quorum_met: bool
    weighted_scores: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0)


class OrchestrationResult(BaseModel):
    """End-to-end orchestration execution trace and output."""

    correlation_id: str
    status: Literal["completed", "partial", "failed"]
    final_output: dict[str, Any] = Field(default_factory=dict)
    steps_executed: int = 0
    handoffs: list[HandoffEnvelope] = Field(default_factory=list)
    worker_results: list[WorkerResult] = Field(default_factory=list)
    partial_failures: dict[str, str] = Field(default_factory=dict)
    consensus: ConsensusDecision | None = None
    error: str | None = None
