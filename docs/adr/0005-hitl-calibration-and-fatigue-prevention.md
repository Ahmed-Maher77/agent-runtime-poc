# ADR-0005: Calibrated HITL Escalation, Redis Pause/Resume, and Fatigue Batching

## Status
Accepted

## Context
Hardcoding arbitrary confidence thresholds causes either missed errors (false negatives) or operator alert fatigue (false positives). In addition, agent runs paused for human review must survive process restarts.

## Decision
1. Calibrate the escalation threshold via cost-weighted sweep (`fn_cost * FN + fp_cost * FP`, subject to `recall >= min_error_recall`) on `data/historical_confidence.json` (`src/agent_runtime/hitl/calibration.py`).
2. Persist `PausedRunState` and approval lookup indices to Redis (`hitl:run:{run_id}`, `hitl:approval:{approval_id}`), resuming execution on `POST /approvals/webhook` and writing immutable `ApprovalAuditEntry` JSONL records.
3. Order pending reviews in `ApprovalPriorityQueue` (`CRITICAL > HIGH > NORMAL > LOW`) and buffer `LOW`-priority items in `LowPriorityBatcher` into consolidated Slack digests.

## Consequences
- Threshold selection is reproducible and backed by confusion counts (`reports/escalation-calibration.md`).
- Urgent escalations notify immediately while low-priority requests are consolidated to reduce human fatigue.
