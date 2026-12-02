Generated with a deterministic stub model — not real model quality

# Agent Runtime POC — End-to-End Demo Transcript

- **LLM Provider:** `fake-stub` (`fake-llm-v1`)
- **Embedder:** `TfidfSvdEmbedder` (local)

## 1. Memory, Tenant Isolation & Compression (S09-P2 / S09-P3)
- Top vector retrieval hit: `fact-0`
- Episodic events recorded for `acme`: `1`
- Cross-tenant read blocked (`beta -> acme`): `True`
- Working-memory compression: `97` -> `73` tokens (budget `<= 75`)

## 2. Official MCP SDK Session & Audit (S11-P2 / S11-P3)
- MCP server resource `runtime://server/version`: `2.0.0`
- `search_knowledge` top hit: `kb-redis-pool`
- Deprecated `search_knowledge_v1` notice: `search_knowledge_v1 is deprecated; migrate to search_knowledge (v2.0).`
- Prompt template `incident_triage_prompt` messages: `1`
- JSONL audit entries written: `2` (first args_hash prefix `0c8eca2d79fe...`)

## 3. Multi-Agent Orchestration, Consensus & OTel (S07-P1 / P2 / P3)
- Handoff path: `analyst -> reviewer -> analyst -> reviewer`
- Reviewer approved after revision: `True` (revisions=1)
- Consensus decision: `scale_pool` (quorum_met=True, isolated failures=['voter-net'])
- OTel spans captured: `6` sharing trace_id `b3ef832c503049140f90c22a4d8379bf` and correlation_id `demo-corr-01`

## 4. Structured Output Repair, Migration & Prometheus (S13-P3)
- Attempts: `2`, repaired: `True`, migrated_from: `1.0`
- Violation rate (`AgentAnalysis@2.0`): `0.5000`

## 5. HITL Calibration, Pause/Resume Webhook & Fatigue Prevention (S12-P2 / P3)
- Calibrated confidence threshold: `0.75` (TP=52, FP=11, FN=2, TN=35, recall=96.30%)
- Paused run `067e6740ad3c` (`status=paused`) -> resumed via `/approvals/webhook` (`status=completed`, approver=`ahmed.maher@example.com`)
- Pending priority queue size before decision: `3`; low-priority buffered: `2` -> flushed in single digest (`count=2`)
- Approval audit entries recorded: `1`
- Demo-only note: escalation is forced with `confidence_override`, which is disabled by default (`ENABLE_DEMO_CONFIDENCE_OVERRIDE`); the API calls used an API key bound to tenant `acme` and the webhook secret
