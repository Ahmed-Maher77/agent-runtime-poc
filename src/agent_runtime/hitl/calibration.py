"""Confidence-based escalation threshold calibration on historical labeled decisions."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field


class HistoricalSample(BaseModel):
    """A single labeled historical decision used for threshold calibration."""

    id: str
    confidence: float = Field(ge=0.0, le=1.0)
    correct: bool
    priority: str = "normal"
    category: str = "general"


class ConfusionCounts(BaseModel):
    """Confusion matrix counts for escalation (`escalate = confidence < threshold`, positive = error)."""

    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    f2: float
    escalation_rate: float
    total_cost: float


class CalibrationResult(BaseModel):
    """Calibrated escalation threshold, selected confusion metrics, and sweep curve."""

    threshold: float
    confusion: ConfusionCounts
    fn_cost: float
    fp_cost: float
    min_error_recall: float
    sample_count: int
    candidates: list[ConfusionCounts] = Field(default_factory=list)


def load_historical_samples(path: Path) -> list[HistoricalSample]:
    """Load labeled confidence calibration samples from a JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [HistoricalSample.model_validate(item) for item in data]


def evaluate_threshold(
    samples: Sequence[HistoricalSample],
    threshold: float,
    *,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
) -> ConfusionCounts:
    """Compute exact confusion counts for escalating when `confidence < threshold`."""
    tp = fp = fn = tn = 0
    for s in samples:
        escalated = s.confidence < threshold
        should_escalate = not s.correct
        if escalated and should_escalate:
            tp += 1
        elif escalated and not should_escalate:
            fp += 1
        elif not escalated and should_escalate:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    denom_f2 = 4 * precision + recall
    f2 = (5 * precision * recall / denom_f2) if denom_f2 > 0 else 0.0
    total = len(samples)
    escalation_rate = (tp + fp) / total if total > 0 else 0.0
    total_cost = fn_cost * fn + fp_cost * fp

    return ConfusionCounts(
        threshold=round(threshold, 2),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        f2=round(f2, 4),
        escalation_rate=round(escalation_rate, 4),
        total_cost=round(total_cost, 2),
    )


def calibrate_threshold(
    samples: Sequence[HistoricalSample],
    *,
    fn_cost: float = 5.0,
    fp_cost: float = 1.0,
    min_error_recall: float = 0.85,
) -> CalibrationResult:
    """Sweep thresholds 0.10..0.95 (step 0.01) minimizing cost subject to recall constraint."""
    if not samples:
        raise ValueError("Cannot calibrate threshold on empty sample list")

    candidates = [
        evaluate_threshold(samples, step / 100.0, fn_cost=fn_cost, fp_cost=fp_cost)
        for step in range(10, 96)
    ]
    feasible = [c for c in candidates if c.recall >= min_error_recall]
    pool = feasible if feasible else candidates
    best = min(pool, key=lambda c: (c.total_cost, -c.f2, c.escalation_rate))

    return CalibrationResult(
        threshold=best.threshold,
        confusion=best,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
        min_error_recall=min_error_recall,
        sample_count=len(samples),
        candidates=candidates,
    )
