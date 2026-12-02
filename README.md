# agent-runtime-poc

A Python 3.11+ multi-agent runtime POC featuring supervisor-worker orchestration with loop guards and OpenTelemetry correlation tracing, Pydantic structured-output repair and schema migration, tenant-isolated hybrid memory, an official `mcp` SDK server/client, and calibrated human-in-the-loop (HITL) escalation with Redis pause/resume.

## Architecture

```mermaid
flowchart TB
    User["CLI Demo / FastAPI Client"] --> API["FastAPI Service (src/agent_runtime/api/app.py)"]
    API --> Sup["Supervisor & Loop Guard (S07)"]
    Sup --> Workers["Specialists: Researcher / Analyst <-> Reviewer / MCPToolWorker"]
    Sup --> Consensus["Quorum Consensus Engine"]
    API --> SO["Structured Output Runner & SchemaRegistry v1->v2 (S13)"]
    SO --> Metrics["Prometheus /metrics (violation_rate)"]
    Sup --> OTel["OpenTelemetry Spans (correlation_id + traceparent)"]

    API --> Mem["Memory & Tenant ACLs (S09)"]
    Mem --> STM["Redis Short-Term Memory (TTL)"]
    Mem --> Vec["VectorFactStore (TF-IDF+SVD / Hashing / OpenAI)"]
    Mem --> Epi["EpisodicMemory (Timestamped Events)"]
    Mem --> Comp["WorkingMemoryCompressor (Token Budget)"]

    Workers --> MCPClient["Official MCP ClientSession (S11)"]
    MCPClient <-->|stdio / HTTP+SSE Bearer Auth| MCPServer["MCPServer (Rate Limit + JSONL Audit)"]
    API -->|/mcp| MCPServer

    API --> HITL["HITL ApprovalWorkflowManager (S12)"]
    HITL --> Cal["Calibrated Threshold"]
    HITL --> PQ["PriorityQueue + LowPriorityBatcher"]
    HITL --> Slack["Optional Slack Webhook"]
    API -->|/approvals/webhook| HITL
```

## Quickstart & How to Run

### 1. Install Dependencies (`uv`)
```bash
uv sync --python 3.12
```

### 2. Run the End-to-End CLI Demo
```bash
uv run python -m agent_runtime.demo
```
To regenerate the demo transcript report (`reports/demo-run-stub.md`):
```bash
uv run python -m agent_runtime.demo --write-report reports/demo-run-stub.md
```

### 3. Run the FastAPI Service
```bash
uv run uvicorn agent_runtime.api.app:app --host 0.0.0.0 --port 8000
```
Key endpoints:
- `GET /health` — runtime provider and calibrated threshold status
- `GET /metrics` — Prometheus exposition format (`structured_output_violation_rate`, counters)
- `POST /runs` / `GET /runs/{run_id}` — execute or inspect persisted runs
- `POST /approvals/webhook` — resume or reject paused HITL runs
- `GET /approvals/pending`, `POST /approvals/flush-batch`, `GET /approvals/audit`
- `/mcp` — Bearer/`X-API-Key`-authenticated MCP streamable HTTP endpoint

### 4. Run with Docker Compose (App + Redis)
```bash
docker compose up --build
```

### 5. Run Standalone MCP Server (`stdio` or HTTP/SSE)
```bash
uv run python -m agent_runtime.mcp_server.cli --transport stdio
uv run python -m agent_runtime.mcp_server.cli --transport streamable-http --port 8001
```

### 6. Run Verification, Benchmarks & Reports
```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy src
uv run pytest -v
uv run python scripts/benchmark_memory.py
uv run python scripts/calibrate_escalation.py
uv run python scripts/run_structured_regression.py
```
To run the live Redis integration test against a running Redis instance:
```bash
REDIS_URL=redis://localhost:6379/0 uv run pytest -v -m integration
```

## Demo Walkthrough (Stub Model Output)

Running `uv run python -m agent_runtime.demo --write-report reports/demo-run-stub.md` with the deterministic `FakeLLM` stub (`fake-llm-v1`) exercised all six subsystems (see [demo-run-stub.md](reports/demo-run-stub.md)):

1. **Memory & Isolation (S09):** Retrieved `fact-0` via `TfidfSvdEmbedder`, recorded `1` episodic event for tenant `acme`, blocked cross-tenant read `beta -> acme` (`TenantAccessDeniedError`), and compressed working memory from `97` to `73` tokens (within `<= 75` token budget).
2. **Official MCP SDK Session (S11):** Connected over `stdio`, read `runtime://server/version` (`2.0.0`), executed `search_knowledge` (`kb-redis-pool`) and deprecated `search_knowledge_v1` (emits deprecation notice), fetched `incident_triage_prompt`, and wrote `2` SHA-256-hashed JSONL audit entries.
3. **Multi-Agent Orchestration & OTel (S07):** Executed `analyst -> reviewer -> analyst -> reviewer` bidirectional handoff (`approved=True`, `revisions=1`), reached consensus `scale_pool` (`quorum_met=True`) while isolating failing `voter-net`, and emitted `6` OTel spans sharing `correlation_id=demo-corr-01`.
4. **Structured Output Repair & Migration (S13):** Recovered malformed JSON on attempt `2` (`repaired=True`), migrated `1.0 -> 2.0`, and recorded `structured_output_violation_rate = 0.5000` for `AgentAnalysis@2.0`.
5. **HITL Calibration, Webhook Resume & Fatigue Prevention (S12):** Calibrated threshold `0.75`, paused low-confidence run (`0.62`), buffered `2` low-priority requests into a single flushed digest, and resumed the paused run via `POST /approvals/webhook` with audit logging.

## Measured Results (From Generated Reports)

- **Memory Retrieval Benchmark** ([memory-benchmark.md](reports/memory-benchmark.md), 40 facts, 20 queries x 15 rounds = 300 timed queries):
  - `TfidfSvdEmbedder (dim=32)`: Recall@1 `90.00%`, Recall@3 `95.00%`, Recall@5 `100.00%`, MRR `0.9292`, Mean `6.841 ms`, p50 `6.765 ms`, p95 `9.099 ms`, p99 `11.410 ms`.
  - `HashingEmbedder (dim=128)`: Recall@1 `50.00%`, Recall@3 `65.00%`, Recall@5 `80.00%`, MRR `0.5992`, Mean `5.337 ms`, p50 `5.466 ms`, p95 `6.649 ms`, p99 `7.405 ms`.
- **HITL Confidence Calibration** ([escalation-calibration.md](reports/escalation-calibration.md), 100 labeled historical decisions):
  - Calibrated threshold `0.75`: `TP=52`, `FP=11`, `FN=2`, `TN=35`, Precision `82.54%`, Recall `96.30%`, F1 `0.8889`, F2 `0.9319`, Escalation Rate `63.00%`, Total Cost `21.00`.
- **Structured Output Regression Replay** ([structured-output-regression-stub.md](reports/structured-output-regression-stub.md)):
  - `baseline-v2.1`: `4/4` passed (`2` migrated v1->v2, `0.00%` violation rate).
  - `candidate-v2.2-upgrade`: `1/4` passed, `3` schema breaks caught (`ValidationError` x2, `JSONDecodeError` x1, `75.00%` violation rate).

## What's Real vs Stubbed

| Component | Status | Notes |
|---|---|---|
| FastAPI service, Pydantic schemas, `/metrics`, `/approvals/webhook` | **Real** | Runs live ASGI HTTP endpoints and Prometheus exposition via `prometheus-client` |
| Official MCP server & client (`mcp` 2.3.0 SDK) | **Real** | Real `MCPServer`, `ClientSession`, `stdio` subprocess JSON-RPC, streamable HTTP/SSE, Bearer auth, rate limiter, JSONL audit |
| Local embedders (`TfidfSvdEmbedder`, `HashingEmbedder`) | **Real** | Real `scikit-learn` + `numpy` cosine vector retrieval and benchmark |
| Calibration, priority queue, low-priority batching, OTel tracing | **Real** | Real threshold sweep on labeled JSON, `heapq` priority queue, InMemory OTel spans with W3C `traceparent` |
| Redis short-term memory & pause/resume persistence | **Real client (`fakeredis` locally, `redis:7-alpine` in CI/Compose)** | Uses `redis.asyncio`; local Docker daemon was unavailable during verification so local tests ran against `fakeredis`, while CI runs `tests/test_redis_integration.py` against `redis:7-alpine` |
| LLM provider (`FakeLLM` vs `OpenAICompatibleProvider` / `OllamaProvider`) | **HTTP adapters real; `FakeLLM` stub used for offline tests & demo** | Local Ollama failed to start and no `OPENAI_API_KEY` was configured; HTTP adapters are tested via `httpx.MockTransport` |
| Slack incoming webhook notifier | **Real HTTP client (`httpx`), mocked/optional in offline tests** | Posts real webhook JSON when `SLACK_WEBHOOK_URL` is set; graceful no-op otherwise |

## Documentation & Evidence

- [Skills Evidence Matrix](docs/skills-evidence.md)
- [Architecture Decision Records](docs/adr/0001-llm-and-embedding-abstraction.md) (`0001`–`0005`)
- [Handoff Failure Postmortem](docs/postmortems/handoff-failure-postmortem.md)
- [Structured Output Postmortem Template](docs/templates/structured-output-postmortem-template.md)
- [MCP Versioning & Deprecation Policy](docs/mcp-versioning.md)
- [License](LICENSE) (MIT — Ahmed Maher)
