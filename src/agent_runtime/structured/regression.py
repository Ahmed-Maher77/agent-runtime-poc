"""Regression replay suite for catching schema-breaking model upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from agent_runtime.structured.repair import extract_json_payload
from agent_runtime.structured.schemas import SchemaRegistry


class RegressionCase(BaseModel):
    """A single recorded model output fixture."""

    case_id: str
    model_tag: str
    raw_output: str
    expected_valid: bool = True


class CaseFailure(BaseModel):
    """Details of a single regression failure."""

    case_id: str
    error_type: str
    error_message: str
    raw_output: str


class ModelRegressionReport(BaseModel):
    """Aggregated regression replay results for one model snapshot."""

    model_tag: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    migrated_cases: int
    violation_rate: float
    unexpected_regressions: list[CaseFailure] = Field(default_factory=list)
    failures: list[CaseFailure] = Field(default_factory=list)


def load_regression_cases(path: Path) -> list[RegressionCase]:
    """Load recorded model output fixtures from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return [RegressionCase.model_validate(item) for item in data]


def replay_recorded_outputs(
    cases: list[RegressionCase],
    registry: SchemaRegistry,
    *,
    schema_name: str = "AgentAnalysis",
    target_version: str = "2.0",
) -> dict[str, ModelRegressionReport]:
    """Replay recorded outputs grouped by model_tag against the schema registry."""
    grouped: dict[str, list[RegressionCase]] = {}
    for case in cases:
        grouped.setdefault(case.model_tag, []).append(case)

    reports: dict[str, ModelRegressionReport] = {}
    for model_tag, tag_cases in grouped.items():
        passed = 0
        failed = 0
        migrated = 0
        failures: list[CaseFailure] = []
        unexpected_regressions: list[CaseFailure] = []

        for case in tag_cases:
            try:
                parsed: Any = extract_json_payload(case.raw_output)
                if not isinstance(parsed, dict):
                    raise TypeError(f"Expected JSON object, got {type(parsed).__name__}")
                _, migrated_from = registry.validate_and_migrate(
                    schema_name,
                    parsed,
                    target_version=target_version,
                )
                passed += 1
                if migrated_from is not None:
                    migrated += 1
            except (json.JSONDecodeError, TypeError, ValidationError, ValueError, KeyError) as exc:
                failed += 1
                failure = CaseFailure(
                    case_id=case.case_id,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                    raw_output=case.raw_output,
                )
                failures.append(failure)
                if case.expected_valid:
                    unexpected_regressions.append(failure)

        total = len(tag_cases)
        reports[model_tag] = ModelRegressionReport(
            model_tag=model_tag,
            total_cases=total,
            passed_cases=passed,
            failed_cases=failed,
            migrated_cases=migrated,
            violation_rate=round(failed / total, 4) if total else 0.0,
            unexpected_regressions=unexpected_regressions,
            failures=failures,
        )
    return reports
