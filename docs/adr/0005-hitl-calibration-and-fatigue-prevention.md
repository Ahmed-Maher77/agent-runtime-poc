# ADR-0005: Calibrated HITL Escalation, Redis Pause/Resume, and Fatigue Batching

## Status
Accepted

## Context
Hardcoding arbitrary confidence thresholds causes either missed errors (false negatives) or operator alert fatigue (false positives). In addition, agent runs paused for human review must survive process restarts.

## Decision
1. Calibrate the escalation threshold via cost-weighted sweep (`fn_cost * FN + fp_cost * FP`, subject to `recall >= min_error_recall`) on `data/historical_confidence.json` (`src/agent_runtime/hitl/calibration.py`).
2. Persist `PausedRunState` and approval lookup indices to Redis (`hitl:run:{run_id}`, `hitl:approval:{approval_id}`), resuming execution on `POST /approvals/webhook` and writing immutable `ApprovalAuditEntry` JSONL records.
3. Claim each decision atomically (`SET hitl:decided:{approval_id} NX`) before running the executor so concurrent webhook calls cannot execute the action twice; the loser receives HTTP 409. The claim is released if the executor fails.
4. Protect every `/approvals/*` endpoint with a shared secret (`APPROVAL_WEBHOOK_SECRET`, constant-time compare, `503` when unset). `approver_id` is asserted by the caller holding that secret; it is not independently verified.
5. Order pending reviews in `ApprovalPriorityQueue` (`CRITICAL > HIGH > NORMAL > LOW`) and buffer `LOW`-priority items in `LowPriorityBatcher` into consolidated Slack digests.

## Limitations
- "Resume" updates the stored `PausedRunState` and runs the configured `ResumeExecutor`; the default executor is a stub.
- The priority queue, the low-priority batcher buffer and the in-memory audit list live in process memory and are not durable across restarts; only run state and the approval index are in Redis.
- `data/historical_confidence.json` is hand-written synthetic data and the calibration is evaluated in-sample, so the threshold demonstrates the method, not production performance.
- `POST /runs` uses canned `FakeLLM` payloads by default, so the confidence that triggers escalation is not model-derived. `confidence_override` is test/demo-only and disabled unless `ENABLE_DEMO_CONFIDENCE_OVERRIDE=true`.

## Consequences
- Threshold selection is reproducible and backed by confusion counts (`reports/escalation-calibration.md`).
- Urgent escalations notify immediately while low-priority requests are consolidated to reduce human fatigue.
