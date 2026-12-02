"""Human-in-the-loop (HITL) escalation, calibration, pause/resume, and alert batching."""

from agent_runtime.hitl.audit import ApprovalAuditEntry, ApprovalAuditLog
from agent_runtime.hitl.calibration import (
    CalibrationResult,
    ConfusionCounts,
    HistoricalSample,
    calibrate_threshold,
    evaluate_threshold,
    load_historical_samples,
)
from agent_runtime.hitl.notifier import NotificationResult, SlackNotifier
from agent_runtime.hitl.queue import (
    ApprovalBatchDigest,
    ApprovalPriorityQueue,
    ApprovalRequest,
    LowPriorityBatcher,
    Priority,
)
from agent_runtime.hitl.workflow import ApprovalWorkflowManager, PausedRunState

__all__ = [
    "ApprovalAuditEntry",
    "ApprovalAuditLog",
    "ApprovalBatchDigest",
    "ApprovalPriorityQueue",
    "ApprovalRequest",
    "ApprovalWorkflowManager",
    "CalibrationResult",
    "ConfusionCounts",
    "HistoricalSample",
    "LowPriorityBatcher",
    "NotificationResult",
    "PausedRunState",
    "Priority",
    "SlackNotifier",
    "calibrate_threshold",
    "evaluate_threshold",
    "load_historical_samples",
]
