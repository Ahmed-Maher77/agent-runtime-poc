# ADR-0002: Supervisor Routing, Payload-Aware Loop Guard, and Consensus Isolation

## Status
Accepted

## Context
Multi-agent workflows require dynamic routing, bidirectional revision cycles (`analyst <-> reviewer`), loop protection, partial-failure isolation, and cross-agent distributed tracing.

## Decision
1. Model handoffs with typed `HandoffEnvelope` and `WorkerResult` Pydantic contracts (`src/agent_runtime/orchestration/schemas.py`).
2. Enforce `max_steps` and a TTL-backed `VisitedStateRegistry` (`loop_guard.py`) hashing canonical `(target_agent, task, stable_payload)` while stripping only volatile transport keys (`handoff_id`, `created_at`, `trace_context`, `step`).
3. Isolate worker and voter failures using `asyncio.gather(..., return_exceptions=True)` in `Supervisor.run_parallel` and `ConsensusEngine.decide` with explicit `min_quorum` and tie fallback (`"escalate"`).
4. Propagate W3C `traceparent` headers inside `HandoffEnvelope.trace_context` and tag every OTel span with `agent.correlation_id`.

## Consequences
- Legitimate bidirectional revisions succeed without false-positive loop errors (see `docs/postmortems/handoff-failure-postmortem.md`).
- Single voter/worker failures degrade gracefully rather than crashing the supervisor.
