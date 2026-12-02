Generated with a deterministic stub model — not real model quality

# Structured Output Regression & Repair Report

Fixture: `tests/fixtures/recorded_model_outputs.json`

## Recorded Model Upgrade Replay

| Model Snapshot | Total | Passed | Failed | Migrated (v1->v2) | Violation Rate |
|---|---:|---:|---:|---:|---:|
| `baseline-v2.1` | 4 | 4 | 0 | 2 | 0.00% |
| `candidate-v2.2-upgrade` | 4 | 1 | 3 | 0 | 75.00% |

### Detected Failures

- `baseline-v2.1`: 0 failures
- `candidate-v2.2-upgrade` / `cand-02-renamed-field`: `ValidationError`
- `candidate-v2.2-upgrade` / `cand-03-invalid-enum`: `ValidationError`
- `candidate-v2.2-upgrade` / `cand-04-prose-leak`: `JSONDecodeError`

## Repair Loop Execution (FakeLLM Stub)

- Run 1: attempts=1, repaired=False, migrated_from=none, severity=low
- Run 2: attempts=2, repaired=True, migrated_from=none, severity=medium
- Run 3: attempts=2, repaired=True, migrated_from=1.0, severity=high

- Computed violation rate (`AgentAnalysis@2.0`): `0.4000`

## Prometheus Metrics Excerpt

```text
structured_output_attempts_total{schema="AgentAnalysis",version="2.0"} 5.0
structured_output_attempts_created{schema="AgentAnalysis",version="2.0"} 1.7962273832336605e+09
structured_output_violations_total{error_type="JSONDecodeError",schema="AgentAnalysis",version="2.0"} 1.0
structured_output_violations_total{error_type="ValidationError",schema="AgentAnalysis",version="2.0"} 1.0
structured_output_violations_created{error_type="JSONDecodeError",schema="AgentAnalysis",version="2.0"} 1.7962273832346623e+09
structured_output_violations_created{error_type="ValidationError",schema="AgentAnalysis",version="2.0"} 1.796227383236662e+09
structured_output_repairs_succeeded_total{schema="AgentAnalysis",version="2.0"} 2.0
structured_output_repairs_succeeded_created{schema="AgentAnalysis",version="2.0"} 1.796227383236662e+09
structured_output_violation_rate{schema="AgentAnalysis",version="2.0"} 0.4
```
