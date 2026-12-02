"""OpenTelemetry tracing helpers with cross-agent correlation IDs."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator


class TracingManager:
    """Manages an isolated TracerProvider with in-memory span capture for tests and demos."""

    def __init__(
        self,
        service_name: str = "agent-runtime-poc",
        *,
        console_export: bool = False,
    ) -> None:
        self.exporter = InMemorySpanExporter()
        resource = Resource.create({"service.name": service_name})
        self.provider = TracerProvider(resource=resource)
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        if console_export:
            self.provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        self.tracer = self.provider.get_tracer(service_name)
        self._propagator = TraceContextTextMapPropagator()

    def inject_trace_context(self) -> dict[str, str]:
        """Inject the active OTel span context into a W3C traceparent carrier."""
        carrier: dict[str, str] = {}
        self._propagator.inject(carrier)
        return carrier

    def extract_trace_context(self, carrier: dict[str, str]) -> otel_context.Context:
        """Extract an OTel Context from an incoming W3C carrier."""
        return self._propagator.extract(carrier=carrier)

    @contextmanager
    def agent_span(
        self,
        name: str,
        *,
        correlation_id: str,
        agent_name: str,
        handoff_id: str | None = None,
        step: int | None = None,
        parent_context: otel_context.Context | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[trace.Span]:
        """Start an active span tagged with cross-agent correlation metadata."""
        span_attrs: dict[str, Any] = {
            "agent.correlation_id": correlation_id,
            "agent.name": agent_name,
        }
        if handoff_id is not None:
            span_attrs["agent.handoff_id"] = handoff_id
        if step is not None:
            span_attrs["agent.step"] = step
        if attributes:
            span_attrs.update(attributes)

        with self.tracer.start_as_current_span(
            name,
            context=parent_context,
            attributes=span_attrs,
        ) as span:
            yield span

    def get_finished_spans(self) -> Sequence[ReadableSpan]:
        """Return all completed spans captured in memory."""
        return self.exporter.get_finished_spans()

    def clear_spans(self) -> None:
        """Clear all captured in-memory spans."""
        self.exporter.clear()
