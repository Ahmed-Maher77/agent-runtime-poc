# Structured Output Postmortem Template

## Incident Metadata
- **Date / Time (UTC):** YYYY-MM-DD HH:MM UTC
- **Service / Agent:** `<agent-name>`
- **Schema & Version:** `<SchemaName>@<version>` (e.g., `AgentAnalysis@2.0`)
- **Model / Provider:** `<provider>/<model>`
- **Detection Source:** Prometheus alert (`structured_output_violation_rate > threshold`) / Regression replay suite / Dead-letter queue
- **Severity:** `SEV-1` | `SEV-2` | `SEV-3`

## Summary
Brief 2-3 sentence summary of what broke, which downstream consumer was impacted, and how long the violation spike lasted.

## Impact & Metrics
- **Baseline violation rate:** `<X%>`
- **Peak violation rate:** `<Y%>`
- **Repair-loop recovery rate:** `<Z%>`
- **Exhausted requests (hard failures):** `<count>`

## Root Cause
Describe the exact schema violation (e.g., renamed field after model snapshot upgrade, unescaped markdown fences, invalid enum literal, missing required property).

### Sample Failing Output
```json
{
  "example": "paste sanitized failing raw model output"
}
```

### Validation Error
```text
Paste exact Pydantic ValidationError or JSONDecodeError
```

## Resolution & Mitigation
- **Immediate mitigation:** (e.g., pinned prior model snapshot / added backward-compatible schema migration / loosened fence extraction)
- **Permanent fix:** (e.g., updated system prompt & few-shot examples, registered migration in `SchemaRegistry`, added failing case to `tests/fixtures/recorded_model_outputs.json`)

## Action Items
- [ ] Add failing raw output to regression replay fixture (`tests/fixtures/recorded_model_outputs.json`)
- [ ] Verify `scripts/run_structured_regression.py` catches the failure mode
- [ ] Confirm Prometheus `structured_output_violation_rate` returns to baseline
- [ ] Review schema deprecation window if a field contract changed
