"""Tests for S13-P3 structured output repair loop, schema migration, metrics, and regression."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_runtime.llm import FakeLLM, LLMMessage
from agent_runtime.structured import (
    AgentAnalysisV2,
    StructuredOutputExhaustedError,
    StructuredOutputMetrics,
    StructuredOutputRunner,
    build_default_registry,
    load_regression_cases,
    replay_recorded_outputs,
)


async def test_repair_loop_recovers_with_exponential_backoff() -> None:
    delays: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        delays.append(seconds)

    llm = FakeLLM(
        responses=[
            "not json at all",
            (
                '{"schema_version": "2.0", "summary": "short", "severity": "bogus", '
                '"confidence": 0.5, "actions": []}'
            ),
            (
                '{"schema_version": "2.0", "summary": "Database pool exhausted", '
                '"severity": "high", "confidence": 0.89, '
                '"actions": [{"description": "Increase max pool size", "priority": "high"}]}'
            ),
        ]
    )
    metrics = StructuredOutputMetrics()
    runner = StructuredOutputRunner(
        llm,
        metrics=metrics,
        registry=build_default_registry(),
        max_attempts=3,
        base_delay_s=0.1,
        backoff_factor=2.0,
        sleep_fn=fake_sleep,
    )

    result = await runner.generate_structured(
        [LLMMessage(role="user", content="Triage DB outage")],
        AgentAnalysisV2,
        schema_name="AgentAnalysis",
        target_version="2.0",
    )
    assert result.attempts == 3
    assert result.repaired is True
    assert result.value.severity == "high"
    assert delays == [0.1, 0.2]

    # Re-prompt must include both failed output and validation error text
    second_call_last_msg = llm.calls[1]["messages"][-1]["content"]
    assert "not json at all" in second_call_last_msg
    assert "Validation error" in second_call_last_msg

    # 2 violations out of 3 attempts => 2/3 violation rate
    assert metrics.get_violation_rate("AgentAnalysis", "2.0") == pytest.approx(2 / 3)
    prom_bytes, content_type = metrics.render_prometheus()
    prom_text = prom_bytes.decode("utf-8")
    assert "text/plain" in content_type
    assert 'structured_output_violation_rate{schema="AgentAnalysis",version="2.0"}' in prom_text
    assert (
        'structured_output_repairs_succeeded_total{schema="AgentAnalysis",version="2.0"} 1.0'
        in prom_text
    )


async def test_repair_loop_exhaustion_raises_error() -> None:
    llm = FakeLLM(responses=["bad1", "bad2"])
    metrics = StructuredOutputMetrics()
    runner = StructuredOutputRunner(
        llm,
        metrics=metrics,
        max_attempts=2,
        base_delay_s=0.0,
    )
    with pytest.raises(StructuredOutputExhaustedError) as exc_info:
        await runner.generate_structured(
            [LLMMessage(role="user", content="fail")],
            AgentAnalysisV2,
            schema_name="AgentAnalysis",
            target_version="2.0",
        )
    assert exc_info.value.attempts == 2
    assert len(exc_info.value.last_errors) == 2
    assert metrics.get_violation_rate("AgentAnalysis", "2.0") == pytest.approx(1.0)


async def test_schema_registry_v1_to_v2_migration() -> None:
    registry = build_default_registry()
    v1_payload = (
        '{"schema_version": "1.0", "summary": "Legacy alert format", '
        '"risk_level": "medium", "confidence": 0.77, '
        '"recommendations": ["Restart worker", "Verify metrics"]}'
    )
    llm = FakeLLM(responses=[v1_payload])
    runner = StructuredOutputRunner(llm, registry=registry, max_attempts=2, base_delay_s=0.0)
    res = await runner.generate_structured(
        [LLMMessage(role="user", content="Analyze")],
        AgentAnalysisV2,
        schema_name="AgentAnalysis",
        target_version="2.0",
    )
    assert res.migrated_from == "1.0"
    assert res.value.schema_version == "2.0"
    assert res.value.severity == "medium"
    assert len(res.value.actions) == 2
    assert res.value.actions[0].priority == "medium"


def test_regression_replay_catches_candidate_schema_breaks() -> None:
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "recorded_model_outputs.json"
    cases = load_regression_cases(fixture_path)
    reports = replay_recorded_outputs(cases, build_default_registry())

    baseline = reports["baseline-v2.1"]
    assert baseline.failed_cases == 0
    assert baseline.migrated_cases == 2
    assert baseline.violation_rate == 0.0

    candidate = reports["candidate-v2.2-upgrade"]
    assert candidate.passed_cases == 1
    assert candidate.failed_cases == 3
    assert candidate.violation_rate == pytest.approx(0.75)


async def test_unknown_schema_version_triggers_repair_not_keyerror() -> None:
    registry = build_default_registry()
    unknown = (
        '{"schema_version": "3.0", "summary": "Future format", "severity": "low", '
        '"confidence": 0.9, '
        '"actions": [{"description": "Check logs", "priority": "low"}]}'
    )
    valid = (
        '{"schema_version": "2.0", "summary": "Repaired", "severity": "low", '
        '"confidence": 0.9, '
        '"actions": [{"description": "Check logs", "priority": "low"}]}'
    )
    llm = FakeLLM(responses=[unknown, valid])
    metrics = StructuredOutputMetrics()
    runner = StructuredOutputRunner(
        llm, metrics=metrics, registry=registry, max_attempts=3, base_delay_s=0.0
    )
    res = await runner.generate_structured(
        [LLMMessage(role="user", content="Analyze")],
        AgentAnalysisV2,
        schema_name="AgentAnalysis",
        target_version="2.0",
    )
    assert res.attempts == 2
    assert res.repaired is True
    assert res.value.summary == "Repaired"

    # Persistently unknown versions exhaust the loop with the normal error, not a raw KeyError.
    bad_runner = StructuredOutputRunner(
        FakeLLM(responses=[unknown, unknown]),
        registry=registry,
        max_attempts=2,
        base_delay_s=0.0,
    )
    with pytest.raises(StructuredOutputExhaustedError) as exc_info:
        await bad_runner.generate_structured(
            [LLMMessage(role="user", content="Analyze")],
            AgentAnalysisV2,
            schema_name="AgentAnalysis",
            target_version="2.0",
        )
    assert exc_info.value.attempts == 2
    assert "3.0" in exc_info.value.last_errors[0]
