"""Tests for S07-P1/P2/P3 multi-agent orchestration, loop guard, consensus, and OTel spans."""

from __future__ import annotations

import pytest

from agent_runtime.llm import FakeLLM
from agent_runtime.orchestration import (
    AnalystWorker,
    CallableWorker,
    ConsensusEngine,
    ConsensusVoterWorker,
    HandoffEnvelope,
    LoopDetectedError,
    MaxStepsExceededError,
    ResearchWorker,
    ReviewerWorker,
    Supervisor,
    VisitedStateRegistry,
    WorkerResult,
)
from agent_runtime.telemetry import TracingManager


async def test_dynamic_routing_and_bidirectional_revision_handoff() -> None:
    llm = FakeLLM(
        responses=[
            '{"target_agent": "analyst", "reason": "needs root cause draft", '
            '"subtask": "analyze outage"}'
        ]
    )
    tracing = TracingManager()
    supervisor = Supervisor(
        workers=[
            ResearchWorker(),
            AnalystWorker(route_to_reviewer=True),
            ReviewerWorker(),
        ],
        llm=llm,
        tracing=tracing,
        max_steps=6,
    )

    result = await supervisor.run(
        "Investigate checkout outage",
        correlation_id="corr-bidir-01",
    )

    assert result.status == "completed"
    # analyst -> reviewer (needs_revision) -> analyst (revised) -> reviewer (approved)
    assert [h.target_agent for h in result.handoffs] == [
        "analyst",
        "reviewer",
        "analyst",
        "reviewer",
    ]
    assert result.final_output["approved"] is True
    assert result.final_output["revision_count"] == 1

    # Verify OTel span hierarchy and cross-agent correlation IDs
    spans = tracing.get_finished_spans()
    assert len(spans) == 5  # 1 supervisor + 4 worker spans
    trace_ids = {s.context.trace_id for s in spans}
    assert len(trace_ids) == 1
    corr_ids = {s.attributes.get("agent.correlation_id") for s in spans}
    assert corr_ids == {"corr-bidir-01"}
    sup_span = next(s for s in spans if s.name == "supervisor.run")
    worker_spans = [s for s in spans if s.name != "supervisor.run"]
    assert all(
        s.parent is not None and s.parent.span_id == sup_span.context.span_id for s in worker_spans
    )


async def test_loop_detection_blocks_identical_state_and_respects_ttl() -> None:
    now = 100.0

    def fake_clock() -> float:
        return now

    async def echo_back(env: HandoffEnvelope) -> WorkerResult:
        return WorkerResult(
            agent="looper",
            status="ok",
            output={"unchanged": True},
            next_agent="looper",
            handoff_id=env.handoff_id,
        )

    guard = VisitedStateRegistry(ttl_seconds=10.0, clock=fake_clock)
    supervisor = Supervisor(
        workers=[CallableWorker("looper", "loops", echo_back)],
        loop_guard=guard,
        max_steps=10,
    )

    with pytest.raises(LoopDetectedError):
        await supervisor.run("loop forever", initial_agent="looper", correlation_id="corr-loop")

    # Advance monotonic clock beyond TTL -> same correlation_id & state becomes allowed again
    now += 11.0
    guard_single = VisitedStateRegistry(ttl_seconds=10.0, clock=fake_clock)
    assert await guard_single.check_and_mark("corr-ttl", "fp-1") is True
    assert await guard_single.check_and_mark("corr-ttl", "fp-1") is False
    now += 11.0
    assert await guard_single.check_and_mark("corr-ttl", "fp-1") is True


async def test_max_steps_enforced() -> None:
    async def forward(env: HandoffEnvelope) -> WorkerResult:
        next_step = int(env.payload.get("counter", 0)) + 1
        return WorkerResult(
            agent="stepper",
            status="ok",
            output={"counter": next_step},
            next_agent="stepper",
            handoff_id=env.handoff_id,
        )

    supervisor = Supervisor(
        workers=[CallableWorker("stepper", "increments state", forward)],
        max_steps=3,
    )
    with pytest.raises(MaxStepsExceededError):
        await supervisor.run("count", initial_agent="stepper", correlation_id="corr-max")


async def test_partial_failure_isolation_and_consensus_voting() -> None:
    async def broken_worker(_env: HandoffEnvelope) -> WorkerResult:
        raise RuntimeError("upstream telemetry endpoint unreachable")

    supervisor = Supervisor(
        workers=[
            ResearchWorker(),
            AnalystWorker(),
            CallableWorker("flaky", "raises error", broken_worker),
        ]
    )
    parallel = await supervisor.run_parallel(
        "Gather diagnostics",
        ["researcher", "analyst", "flaky"],
        correlation_id="corr-par-01",
    )
    assert parallel.status == "partial"
    assert "researcher" in parallel.final_output
    assert "analyst" in parallel.final_output
    assert "flaky" in parallel.partial_failures

    engine = ConsensusEngine(min_quorum=2)
    decision = await engine.decide(
        "Scale Redis pool?",
        [
            ConsensusVoterWorker("voter-a", "approve", confidence=0.91),
            ConsensusVoterWorker("voter-b", "approve", confidence=0.84),
            ConsensusVoterWorker("voter-c", "reject", confidence=0.70, should_fail=True),
        ],
    )
    assert decision.quorum_met is True
    assert decision.decision == "approve"
    assert "voter-c" in decision.failed_voters

    no_quorum = await engine.decide(
        "Scale Redis pool?",
        [
            ConsensusVoterWorker("voter-a", "approve", confidence=0.91),
            ConsensusVoterWorker("voter-b", "reject", should_fail=True),
            ConsensusVoterWorker("voter-c", "reject", should_fail=True),
        ],
    )
    assert no_quorum.quorum_met is False
    assert no_quorum.decision == "escalate"
