"""Supervisor-worker dynamic routing, bidirectional handoffs, partial failure, and OTel spans."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Sequence
from typing import Any

from agent_runtime.llm import LLMMessage, LLMProvider
from agent_runtime.orchestration.consensus import ConsensusEngine
from agent_runtime.orchestration.loop_guard import (
    LoopDetectedError,
    MaxStepsExceededError,
    VisitedStateRegistry,
    compute_state_fingerprint,
)
from agent_runtime.orchestration.schemas import (
    HandoffEnvelope,
    OrchestrationResult,
    RoutingDecision,
    WorkerResult,
)
from agent_runtime.orchestration.workers import AgentWorker, ConsensusVoterWorker
from agent_runtime.structured import StructuredOutputRunner
from agent_runtime.telemetry import TracingManager


class Supervisor:
    """Coordinates specialist workers with Pydantic handoffs, loop guards, and OTel spans."""

    def __init__(
        self,
        workers: Sequence[AgentWorker],
        *,
        llm: LLMProvider | None = None,
        tracing: TracingManager | None = None,
        loop_guard: VisitedStateRegistry | None = None,
        max_steps: int = 8,
    ) -> None:
        self.workers: dict[str, AgentWorker] = {w.name: w for w in workers}
        self.llm = llm
        self.tracing = tracing or TracingManager()
        self.loop_guard = loop_guard or VisitedStateRegistry(ttl_seconds=30.0)
        self.max_steps = max_steps
        self._router_runner = (
            StructuredOutputRunner(llm, max_attempts=2, base_delay_s=0.0) if llm else None
        )

    async def route_initial_worker(self, task: str) -> RoutingDecision:
        """Select the initial specialist worker dynamically using LLM or capability matching."""
        if self._router_runner is not None:
            roster = "\n".join(
                f"- {name}: {worker.capabilities}" for name, worker in self.workers.items()
            )
            prompt = (
                "Choose the best worker for this task and return JSON matching RoutingDecision.\n"
                f"Available workers:\n{roster}\n\nTask: {task}"
            )
            result = await self._router_runner.generate_structured(
                [LLMMessage(role="user", content=prompt)],
                RoutingDecision,
            )
            if result.value.target_agent in self.workers:
                return result.value

        lowered = task.lower()
        if "research" in lowered and "researcher" in self.workers:
            return RoutingDecision(target_agent="researcher", reason="keyword match", subtask=task)
        if "review" in lowered and "reviewer" in self.workers:
            return RoutingDecision(target_agent="reviewer", reason="keyword match", subtask=task)
        first_worker = next(iter(self.workers))
        return RoutingDecision(target_agent=first_worker, reason="default specialist", subtask=task)

    async def run(
        self,
        task: str,
        *,
        initial_agent: str | None = None,
        payload: dict[str, Any] | None = None,
        correlation_id: str | None = None,
        voters: Sequence[ConsensusVoterWorker] | None = None,
        consensus_engine: ConsensusEngine | None = None,
    ) -> OrchestrationResult:
        """Execute a supervisor-orchestrated workflow with bidirectional handoffs."""
        corr_id = correlation_id or uuid.uuid4().hex[:12]
        current_payload = dict(payload or {})
        handoffs: list[HandoffEnvelope] = []
        results: list[WorkerResult] = []
        partial_failures: dict[str, str] = {}

        with self.tracing.agent_span(
            "supervisor.run",
            correlation_id=corr_id,
            agent_name="supervisor",
            attributes={"agent.task": task},
        ):
            if initial_agent is not None:
                if initial_agent not in self.workers:
                    raise KeyError(f"Unknown initial_agent {initial_agent!r}")
                current_agent: str | None = initial_agent
                current_subtask = task
            else:
                decision = await self.route_initial_worker(task)
                current_agent = decision.target_agent
                current_subtask = decision.subtask

            source_agent = "supervisor"
            parent_handoff_id: str | None = None
            step = 0

            while current_agent is not None:
                step += 1
                if step > self.max_steps:
                    raise MaxStepsExceededError(
                        f"Exceeded max_steps={self.max_steps} for correlation_id={corr_id}"
                    )

                if current_agent not in self.workers:
                    raise KeyError(f"Unknown target agent {current_agent!r}")

                fingerprint = compute_state_fingerprint(
                    current_agent,
                    current_subtask,
                    current_payload,
                )
                fresh = await self.loop_guard.check_and_mark(corr_id, fingerprint)
                if not fresh:
                    raise LoopDetectedError(
                        f"Loop detected routing to {current_agent!r} for task={current_subtask!r}"
                    )

                trace_carrier = self.tracing.inject_trace_context()
                envelope = HandoffEnvelope(
                    correlation_id=corr_id,
                    source_agent=source_agent,
                    target_agent=current_agent,
                    task=current_subtask,
                    payload=dict(current_payload),
                    step=step,
                    parent_handoff_id=parent_handoff_id,
                    trace_context=trace_carrier,
                )
                handoffs.append(envelope)

                worker = self.workers[current_agent]
                parent_ctx = self.tracing.extract_trace_context(envelope.trace_context)
                with self.tracing.agent_span(
                    f"agent.{worker.name}.handle",
                    correlation_id=corr_id,
                    agent_name=worker.name,
                    handoff_id=envelope.handoff_id,
                    step=step,
                    parent_context=parent_ctx,
                ):
                    try:
                        worker_res = await worker.handle(envelope)
                    except Exception as exc:
                        partial_failures[worker.name] = f"{type(exc).__name__}: {exc}"
                        return OrchestrationResult(
                            correlation_id=corr_id,
                            status="failed",
                            steps_executed=step,
                            handoffs=handoffs,
                            worker_results=results,
                            partial_failures=partial_failures,
                            error=f"Worker {worker.name} failed: {exc}",
                        )

                results.append(worker_res)
                current_payload = {**current_payload, **worker_res.output}
                if worker_res.revision_notes:
                    current_payload["revision_notes"] = worker_res.revision_notes
                else:
                    current_payload.pop("revision_notes", None)

                source_agent = worker.name
                parent_handoff_id = envelope.handoff_id
                current_agent = worker_res.next_agent

            consensus_outcome = None
            if voters:
                engine = consensus_engine or ConsensusEngine()
                with self.tracing.agent_span(
                    "supervisor.consensus",
                    correlation_id=corr_id,
                    agent_name="supervisor",
                ):
                    consensus_outcome = await engine.decide(
                        json.dumps(current_payload, sort_keys=True, default=str),
                        voters,
                        context=current_payload,
                    )
                    partial_failures.update(consensus_outcome.failed_voters)

            final_status: str = "partial" if partial_failures else "completed"
            return OrchestrationResult(
                correlation_id=corr_id,
                status="partial" if final_status == "partial" else "completed",
                final_output=current_payload,
                steps_executed=step,
                handoffs=handoffs,
                worker_results=results,
                partial_failures=partial_failures,
                consensus=consensus_outcome,
            )

    async def run_parallel(
        self,
        task: str,
        worker_names: Sequence[str],
        *,
        payload: dict[str, Any] | None = None,
        correlation_id: str | None = None,
    ) -> OrchestrationResult:
        """Fan out concurrently across workers with partial-failure isolation."""
        corr_id = correlation_id or uuid.uuid4().hex[:12]
        base_payload = dict(payload or {})
        handoffs: list[HandoffEnvelope] = []

        with self.tracing.agent_span(
            "supervisor.parallel_fanout",
            correlation_id=corr_id,
            agent_name="supervisor",
        ):
            trace_carrier = self.tracing.inject_trace_context()

            async def _invoke(idx: int, name: str) -> WorkerResult:
                worker = self.workers[name]
                env = HandoffEnvelope(
                    correlation_id=corr_id,
                    source_agent="supervisor",
                    target_agent=name,
                    task=task,
                    payload=base_payload,
                    step=idx + 1,
                    trace_context=trace_carrier,
                )
                handoffs.append(env)
                parent_ctx = self.tracing.extract_trace_context(env.trace_context)
                with self.tracing.agent_span(
                    f"agent.{name}.handle",
                    correlation_id=corr_id,
                    agent_name=name,
                    handoff_id=env.handoff_id,
                    step=env.step,
                    parent_context=parent_ctx,
                ):
                    return await worker.handle(env)

            outcomes = await asyncio.gather(
                *(_invoke(i, name) for i, name in enumerate(worker_names)),
                return_exceptions=True,
            )

        worker_results: list[WorkerResult] = []
        partial_failures: dict[str, str] = {}
        merged_output: dict[str, Any] = {}

        for name, outcome in zip(worker_names, outcomes, strict=True):
            if isinstance(outcome, BaseException):
                partial_failures[name] = f"{type(outcome).__name__}: {outcome}"
            else:
                worker_results.append(outcome)
                merged_output[name] = outcome.output

        status: str = "failed"
        if worker_results and partial_failures:
            status = "partial"
        elif worker_results:
            status = "completed"

        return OrchestrationResult(
            correlation_id=corr_id,
            status="completed"
            if status == "completed"
            else ("partial" if status == "partial" else "failed"),
            final_output=merged_output,
            steps_executed=len(worker_names),
            handoffs=handoffs,
            worker_results=worker_results,
            partial_failures=partial_failures,
        )
