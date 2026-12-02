"""Prometheus metrics for structured output validation and repair loops."""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    generate_latest,
)


class StructuredOutputMetrics:
    """Tracks attempts, schema violations, repairs, and live violation rates."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.attempts_total = Counter(
            "structured_output_attempts_total",
            "Total structured output validation attempts",
            labelnames=("schema", "version"),
            registry=self.registry,
        )
        self.violations_total = Counter(
            "structured_output_violations_total",
            "Total structured output schema or JSON violations",
            labelnames=("schema", "version", "error_type"),
            registry=self.registry,
        )
        self.repairs_succeeded_total = Counter(
            "structured_output_repairs_succeeded_total",
            "Structured outputs recovered via repair loop",
            labelnames=("schema", "version"),
            registry=self.registry,
        )
        self.exhausted_total = Counter(
            "structured_output_exhausted_total",
            "Structured output calls that exhausted max repair attempts",
            labelnames=("schema", "version"),
            registry=self.registry,
        )
        self.violation_rate = Gauge(
            "structured_output_violation_rate",
            "Ratio of structured output violations to attempts per schema and version",
            labelnames=("schema", "version"),
            registry=self.registry,
        )
        self._attempt_counts: dict[tuple[str, str], int] = {}
        self._violation_counts: dict[tuple[str, str], int] = {}

    def record_attempt(self, schema: str, version: str) -> None:
        key = (schema, version)
        self.attempts_total.labels(schema=schema, version=version).inc()
        self._attempt_counts[key] = self._attempt_counts.get(key, 0) + 1
        self._update_rate(key)

    def record_violation(self, schema: str, version: str, error_type: str) -> None:
        key = (schema, version)
        self.violations_total.labels(schema=schema, version=version, error_type=error_type).inc()
        self._violation_counts[key] = self._violation_counts.get(key, 0) + 1
        self._update_rate(key)

    def record_repair_success(self, schema: str, version: str) -> None:
        self.repairs_succeeded_total.labels(schema=schema, version=version).inc()

    def record_exhausted(self, schema: str, version: str) -> None:
        self.exhausted_total.labels(schema=schema, version=version).inc()

    def get_violation_rate(self, schema: str, version: str) -> float:
        key = (schema, version)
        attempts = self._attempt_counts.get(key, 0)
        if attempts == 0:
            return 0.0
        return self._violation_counts.get(key, 0) / attempts

    def _update_rate(self, key: tuple[str, str]) -> None:
        schema, version = key
        rate = self.get_violation_rate(schema, version)
        self.violation_rate.labels(schema=schema, version=version).set(rate)

    def render_prometheus(self) -> tuple[bytes, str]:
        """Return Prometheus exposition payload and Content-Type header value."""
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
