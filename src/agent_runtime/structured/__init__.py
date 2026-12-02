"""Structured output validation, versioning, repair loop, and regression replay."""

from agent_runtime.structured.metrics import StructuredOutputMetrics
from agent_runtime.structured.regression import (
    CaseFailure,
    ModelRegressionReport,
    RegressionCase,
    load_regression_cases,
    replay_recorded_outputs,
)
from agent_runtime.structured.repair import (
    StructuredOutputExhaustedError,
    StructuredOutputRunner,
    StructuredResult,
    extract_json_payload,
)
from agent_runtime.structured.schemas import (
    ActionItem,
    AgentAnalysisV1,
    AgentAnalysisV2,
    SchemaRegistry,
    build_default_registry,
    migrate_analysis_v1_to_v2,
)

__all__ = [
    "ActionItem",
    "AgentAnalysisV1",
    "AgentAnalysisV2",
    "CaseFailure",
    "ModelRegressionReport",
    "RegressionCase",
    "SchemaRegistry",
    "StructuredOutputExhaustedError",
    "StructuredOutputMetrics",
    "StructuredOutputRunner",
    "StructuredResult",
    "build_default_registry",
    "extract_json_payload",
    "load_regression_cases",
    "migrate_analysis_v1_to_v2",
    "replay_recorded_outputs",
]
