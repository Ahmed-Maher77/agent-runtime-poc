"""Replay recorded outputs and benchmark the structured output repair loop."""

from __future__ import annotations

import asyncio
from pathlib import Path

from agent_runtime.llm import FakeLLM, LLMMessage
from agent_runtime.structured import (
    AgentAnalysisV2,
    StructuredOutputMetrics,
    StructuredOutputRunner,
    build_default_registry,
    load_regression_cases,
    replay_recorded_outputs,
)


async def _run_repair_benchmark() -> tuple[StructuredOutputMetrics, list[str]]:
    metrics = StructuredOutputMetrics()
    registry = build_default_registry()
    llm = FakeLLM(
        responses=[
            # Case 1: valid immediately
            (
                '{"schema_version": "2.0", "summary": "Redis cache hit rate healthy", '
                '"severity": "low", "confidence": 0.92, '
                '"actions": [{"description": "Keep current TTL", "priority": "low"}]}'
            ),
            # Case 2: attempt 1 invalid JSON, attempt 2 repaired
            "Not valid JSON yet",
            (
                '{"schema_version": "2.0", "summary": "Queue depth spike resolved", '
                '"severity": "medium", "confidence": 0.83, '
                '"actions": [{"description": "Scale worker replicas", "priority": "medium"}]}'
            ),
            # Case 3: attempt 1 schema error, attempt 2 v1 payload migrated cleanly
            (
                '{"schema_version": "2.0", "summary": "Bad enum", '
                '"severity": "sev0", "confidence": 0.8, "actions": []}'
            ),
            (
                '{"schema_version": "1.0", "summary": "Legacy v1 payload repaired", '
                '"risk_level": "high", "confidence": 0.86, '
                '"recommendations": ["Fail over primary region"]}'
            ),
        ]
    )
    runner = StructuredOutputRunner(
        llm,
        metrics=metrics,
        registry=registry,
        max_attempts=3,
        base_delay_s=0.0,
    )
    notes: list[str] = []
    for idx in range(3):
        res = await runner.generate_structured(
            [LLMMessage(role="user", content=f"Analyze incident #{idx + 1}")],
            AgentAnalysisV2,
            schema_name="AgentAnalysis",
            target_version="2.0",
        )
        notes.append(
            f"Run {idx + 1}: attempts={res.attempts}, repaired={res.repaired}, "
            f"migrated_from={res.migrated_from or 'none'}, severity={res.value.severity}"
        )
    return metrics, notes


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fixture_path = root / "tests" / "fixtures" / "recorded_model_outputs.json"
    report_path = root / "reports" / "structured-output-regression-stub.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    registry = build_default_registry()
    cases = load_regression_cases(fixture_path)
    reports = replay_recorded_outputs(cases, registry)
    metrics, repair_notes = asyncio.run(_run_repair_benchmark())
    prom_bytes, _ = metrics.render_prometheus()
    prom_lines = [
        line
        for line in prom_bytes.decode("utf-8").splitlines()
        if line.startswith("structured_output_")
    ]

    lines = [
        "Generated with a deterministic stub model — not real model quality",
        "",
        "# Structured Output Regression & Repair Report",
        "",
        f"Fixture: `{fixture_path.relative_to(root).as_posix()}`",
        "",
        "## Recorded Model Upgrade Replay",
        "",
        "| Model Snapshot | Total | Passed | Failed | Migrated (v1->v2) | Violation Rate |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for tag, rep in reports.items():
        lines.append(
            f"| `{tag}` | {rep.total_cases} | {rep.passed_cases} | {rep.failed_cases} "
            f"| {rep.migrated_cases} | {rep.violation_rate:.2%} |"
        )

    lines.extend(["", "### Detected Failures", ""])
    for tag, rep in reports.items():
        if not rep.failures:
            lines.append(f"- `{tag}`: 0 failures")
        else:
            for fail in rep.failures:
                lines.append(f"- `{tag}` / `{fail.case_id}`: `{fail.error_type}`")

    lines.extend(["", "## Repair Loop Execution (FakeLLM Stub)", ""])
    for note in repair_notes:
        lines.append(f"- {note}")

    lines.extend(
        [
            "",
            f"- Computed violation rate (`AgentAnalysis@2.0`): "
            f"`{metrics.get_violation_rate('AgentAnalysis', '2.0'):.4f}`",
            "",
            "## Prometheus Metrics Excerpt",
            "",
            "```text",
            *prom_lines,
            "```",
            "",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
