"""Specialist worker base class and built-in deterministic/LLM-backed workers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Any

from agent_runtime.orchestration.schemas import HandoffEnvelope, Vote, WorkerResult


class AgentWorker(ABC):
    """Abstract specialist worker participating in supervisor routing and handoffs."""

    name: str
    capabilities: str

    @abstractmethod
    async def handle(self, envelope: HandoffEnvelope) -> WorkerResult:
        """Process a validated HandoffEnvelope and return a WorkerResult."""


class ResearchWorker(AgentWorker):
    """Gathers background context and operational facts for a task."""

    def __init__(self, name: str = "researcher") -> None:
        self.name = name
        self.capabilities = "Collect operational context, metrics, and evidence snippets"

    async def handle(self, envelope: HandoffEnvelope) -> WorkerResult:
        evidence = list(envelope.payload.get("evidence", []))
        if not evidence:
            evidence = [
                f"Observed elevated error budget burn for task: {envelope.task}",
                "Verified recent config rollout correlation id",
            ]
        return WorkerResult(
            agent=self.name,
            status="ok",
            output={"evidence": evidence, "summary": f"Collected {len(evidence)} evidence items"},
            confidence=0.9,
            next_agent=envelope.payload.get("then_route_to"),
            handoff_id=envelope.handoff_id,
        )


class AnalystWorker(AgentWorker):
    """Produces draft analyses and incorporates bidirectional reviewer revisions."""

    def __init__(
        self,
        name: str = "analyst",
        *,
        route_to_reviewer: bool = False,
        confidence: float = 0.88,
    ) -> None:
        self.name = name
        self.capabilities = "Synthesize root-cause analysis and incorporate reviewer feedback"
        self.route_to_reviewer = route_to_reviewer
        self.confidence = confidence

    async def handle(self, envelope: HandoffEnvelope) -> WorkerResult:
        revision_notes = envelope.payload.get("revision_notes")
        revision_count = int(envelope.payload.get("revision_count", 0))

        if revision_notes:
            draft = (
                f"Revised analysis for '{envelope.task}' addressing reviewer feedback "
                f"({revision_notes}) with verified mitigation steps."
            )
            return WorkerResult(
                agent=self.name,
                status="ok",
                output={
                    "draft": draft,
                    "checks_included": True,
                    "revision_count": revision_count + 1,
                },
                confidence=min(0.95, self.confidence + 0.05),
                next_agent="reviewer" if self.route_to_reviewer else None,
                handoff_id=envelope.handoff_id,
            )

        draft = f"Initial draft analysis for '{envelope.task}'."
        return WorkerResult(
            agent=self.name,
            status="ok",
            output={
                "draft": draft,
                "checks_included": bool(envelope.payload.get("checks_included", False)),
                "revision_count": revision_count,
            },
            confidence=self.confidence,
            next_agent="reviewer" if self.route_to_reviewer else None,
            handoff_id=envelope.handoff_id,
        )


class ReviewerWorker(AgentWorker):
    """Validates drafts and initiates bidirectional revision handoffs back to analyst."""

    def __init__(self, name: str = "reviewer") -> None:
        self.name = name
        self.capabilities = "Review draft analyses for verification checks and request revisions"

    async def handle(self, envelope: HandoffEnvelope) -> WorkerResult:
        checks_ok = bool(envelope.payload.get("checks_included", False))
        draft = str(envelope.payload.get("draft", ""))
        if not checks_ok:
            return WorkerResult(
                agent=self.name,
                status="needs_revision",
                output={"draft": draft, "approved": False},
                confidence=0.82,
                next_agent="analyst",
                revision_notes="Add rollback verification checks and concrete evidence links.",
                handoff_id=envelope.handoff_id,
            )

        return WorkerResult(
            agent=self.name,
            status="ok",
            output={"draft": draft, "approved": True, "reviewer": self.name},
            confidence=0.94,
            handoff_id=envelope.handoff_id,
        )


class CallableWorker(AgentWorker):
    """Adapter wrapping an async callable for custom behaviors or fault injection in tests."""

    def __init__(
        self,
        name: str,
        capabilities: str,
        fn: Callable[[HandoffEnvelope], Awaitable[WorkerResult]],
    ) -> None:
        self.name = name
        self.capabilities = capabilities
        self._fn = fn

    async def handle(self, envelope: HandoffEnvelope) -> WorkerResult:
        return await self._fn(envelope)


class ConsensusVoterWorker:
    """Produces a Vote on a decision prompt or raises on injected faults."""

    def __init__(
        self,
        name: str,
        choice: str,
        confidence: float = 0.85,
        *,
        rationale: str = "",
        should_fail: bool = False,
    ) -> None:
        self.name = name
        self.choice = choice
        self.confidence = confidence
        self.rationale = rationale or f"{name} voted {choice}"
        self.should_fail = should_fail

    async def vote(self, proposal: str, context: dict[str, Any] | None = None) -> Vote:
        _ = (proposal, context)
        if self.should_fail:
            raise RuntimeError(f"Voter {self.name} timed out or crashed")
        return Vote(
            voter=self.name,
            choice=self.choice,
            confidence=self.confidence,
            rationale=self.rationale,
        )
