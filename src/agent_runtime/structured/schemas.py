"""Versioned Pydantic schemas and backward-compatible schema migration registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, Field


class AgentAnalysisV1(BaseModel):
    """Legacy v1 structured output schema."""

    schema_version: Literal["1.0"] = "1.0"
    summary: str = Field(min_length=5)
    risk_level: Literal["low", "medium", "high"]
    confidence: float = Field(ge=0.0, le=1.0)
    recommendations: list[str] = Field(min_length=1)


class ActionItem(BaseModel):
    """Actionable remediation step introduced in v2."""

    description: str = Field(min_length=3)
    priority: Literal["low", "medium", "high"] = "medium"


class AgentAnalysisV2(BaseModel):
    """Current v2 structured output schema."""

    schema_version: Literal["2.0"] = "2.0"
    summary: str = Field(min_length=5)
    severity: Literal["low", "medium", "high", "critical"]
    confidence: float = Field(ge=0.0, le=1.0)
    actions: list[ActionItem] = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


MigrationFn = Callable[[dict[str, Any]], dict[str, Any]]


def migrate_analysis_v1_to_v2(payload: dict[str, Any]) -> dict[str, Any]:
    """Migrate a validated v1 AgentAnalysis payload into v2 format."""
    v1 = AgentAnalysisV1.model_validate(payload)
    priority_map: dict[str, Literal["low", "medium", "high"]] = {
        "low": "low",
        "medium": "medium",
        "high": "high",
    }
    default_priority = priority_map[v1.risk_level]
    return {
        "schema_version": "2.0",
        "summary": v1.summary,
        "severity": v1.risk_level,
        "confidence": v1.confidence,
        "actions": [
            {"description": rec, "priority": default_priority} for rec in v1.recommendations
        ],
        "evidence_ids": [],
    }


class SchemaRegistry:
    """Registry of versioned Pydantic schemas and backward-compatible migrations."""

    def __init__(self) -> None:
        self._schemas: dict[tuple[str, str], type[BaseModel]] = {}
        self._migrations: dict[tuple[str, str, str], MigrationFn] = {}

    def register(self, name: str, version: str, model: type[BaseModel]) -> None:
        self._schemas[(name, version)] = model

    def register_migration(
        self,
        name: str,
        from_version: str,
        to_version: str,
        fn: MigrationFn,
    ) -> None:
        self._migrations[(name, from_version, to_version)] = fn

    def get_schema(self, name: str, version: str) -> type[BaseModel]:
        try:
            return self._schemas[(name, version)]
        except KeyError as exc:
            raise KeyError(f"Unregistered schema {name!r} version {version!r}") from exc

    def detect_version(self, name: str, payload: dict[str, Any]) -> str:
        if "schema_version" in payload and isinstance(payload["schema_version"], str):
            return payload["schema_version"]
        if name == "AgentAnalysis" and "risk_level" in payload and "severity" not in payload:
            return "1.0"
        return "2.0"

    def validate_and_migrate(
        self,
        name: str,
        payload: dict[str, Any],
        *,
        target_version: str = "2.0",
    ) -> tuple[BaseModel, str | None]:
        """Validate `payload`, migrating from older registered versions if needed."""
        source_version = self.detect_version(name, payload)
        source_model = self.get_schema(name, source_version)
        validated_source = source_model.model_validate(payload)
        if source_version == target_version:
            return validated_source, None

        migration_key = (name, source_version, target_version)
        if migration_key not in self._migrations:
            raise ValueError(
                f"No migration path for {name} from {source_version} to {target_version}"
            )
        migrated_dict = self._migrations[migration_key](validated_source.model_dump())
        target_model = self.get_schema(name, target_version)
        return target_model.model_validate(migrated_dict), source_version


def build_default_registry() -> SchemaRegistry:
    """Create the default SchemaRegistry with AgentAnalysis v1/v2 and migration."""
    registry = SchemaRegistry()
    registry.register("AgentAnalysis", "1.0", AgentAnalysisV1)
    registry.register("AgentAnalysis", "2.0", AgentAnalysisV2)
    registry.register_migration("AgentAnalysis", "1.0", "2.0", migrate_analysis_v1_to_v2)
    return registry
