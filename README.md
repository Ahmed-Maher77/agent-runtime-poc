# agent-runtime-poc

[![CI](https://github.com/Ahmed-Maher77/agent-runtime-poc/actions/workflows/ci.yml/badge.svg)](https://github.com/Ahmed-Maher77/agent-runtime-poc/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A proof of concept for a production-oriented multi-agent runtime in Python. It combines supervisor-worker orchestration with loop guards and OpenTelemetry correlation tracing, Pydantic structured-output repair with schema migration, tenant-isolated hybrid memory, an MCP server and client built on the official `mcp` SDK, and calibrated human-in-the-loop (HITL) escalation with Redis-backed pause and resume. Everything is exposed through a FastAPI service and a runnable CLI demo, and runs offline against a deterministic stub model.

## Screenshot

The FastAPI service's interactive OpenAPI docs (`/docs`), captured from a local `uvicorn` run:

![Swagger UI listing the runtime's endpoints](docs/images/api-docs.png)

## Features

**Orchestration**
- Supervisor-worker topology with dynamic routing, Pydantic handoff schemas, a max-step limit and a TTL visited-state loop guard.
- Bidirectional handoffs (analyst and reviewer), partial-failure isolation and quorum consensus voting.
- Per-agent OpenTelemetry spans that share a correlation ID and W3C `traceparent`.

**Structured output**
- Repair loop that re-prompts with the validation error and the failed output, with exponential backoff and a maximum number of attempts.
- Versioned schema registry with v1 to v2 migration.
- Prometheus metrics (including `structured_output_violation_rate`) and a regression replay over recorded model outputs.

**Memory**
- Redis short-term memory with TTL and session-state serialization.
- Vector fact store with local embedders (`TfidfSvdEmbedder`, `HashingEmbedder`) or an OpenAI-compatible remote embedder.
- Episodic timestamped event log, per-tenant namespaces with read/write ACLs, and budgeted working-memory compression.

**MCP server**
- Official `mcp` SDK server exposing tools, resources and prompts over `stdio` and streamable HTTP/SSE, plus a client session integration.
- Bearer / `X-API-Key` authentication on HTTP, per-caller rate limiting and a JSONL audit log (`who`, `tool`, `args_hash`, `status`, `latency_ms`).
- Versioning and deprecation notices (see [docs/mcp-versioning.md](docs/mcp-versioning.md)).

**Human-in-the-loop**
- Confidence threshold calibrated on a labeled historical set.
- Approval webhook that pauses and resumes runs, with Redis state persistence.
- Priority queue, low-priority batching into a digest to limit reviewer fatigue, an approval audit log, and an optional Slack incoming-webhook notifier.

## Architecture

```mermaid
flowchart TB
    User["CLI demo / API client"] --> API["FastAPI service<br/>api/app.py"]
    API --> Sup["Supervisor + loop guard"]
    Sup --> Workers["Workers: researcher, analyst, reviewer, MCP tool worker"]
    Sup --> Consensus["Quorum consensus"]
    Sup --> OTel["OpenTelemetry spans<br/>correlation_id + traceparent"]
    API --> SO["Structured output runner<br/>schema registry v1 to v2"]
    SO --> Metrics["Prometheus /metrics"]

    API --> Mem["Memory + tenant ACLs"]
    Mem --> STM["Redis short-term memory"]
    Mem --> Vec["Vector fact store"]
    Mem --> Epi["Episodic memory"]
    Mem --> Comp["Working-memory compressor"]

    Workers --> MCPClient["MCP ClientSession"]
    MCPClient <-->|"stdio or streamable HTTP"| MCPServer["MCP server<br/>auth, rate limit, JSONL audit"]
    API -->|"/mcp"| MCPServer

    API --> HITL["HITL approval workflow"]
    HITL --> Cal["Calibrated threshold"]
    HITL --> PQ["Priority queue + low-priority batcher"]
    HITL --> Slack["Optional Slack webhook"]
    API -->|"/approvals/webhook"| HITL
```

## Quick start

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). CI uses Python 3.12.

```bash
uv sync --python 3.12
```

### Configuration

Copy [.env.example](.env.example) to `.env` and adjust as needed. The defaults run fully offline.

| Variable | Purpose |
|---|---|
| `LLM_PROVIDER` | `fake` (default), `openai` or `ollama` |
| `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL` | OpenAI-compatible adapter (optional) |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Ollama adapter (optional) |
| `EMBEDDER_PROVIDER` | `hashing`, `tfidf_svd` or `openai` |
| `REDIS_URL` | Redis for short-term memory and HITL state. If unset, the API falls back to in-process `fakeredis` |
| `MCP_API_KEYS` | Comma-separated `key:caller:tenant[\|tenant2...]` entries used for MCP HTTP auth and for `POST /runs` / `GET /runs/{id}`. Each key is bound to a home tenant (plus optional extra allowed tenants). There is no default: with no keys the HTTP MCP server refuses to start and the run endpoints reject every call. **The values in `.env.example` and the compose file are placeholders; change them.** |
| `APPROVAL_WEBHOOK_SECRET` | Required `X-Webhook-Secret` for every `/approvals/*` endpoint (compared in constant time). If unset those endpoints return `503`. `approver_id` is asserted by the caller that holds this secret and is not verified against an identity provider; an optional `X-Approver-Id` header must match it if sent |
| `SLACK_WEBHOOK_URL` | Optional Slack notifications |
| `ENABLE_DEMO_CONFIDENCE_OVERRIDE` | Test/demo only (default `false`). When `true`, `POST /runs` honours `confidence_override`, which skips human approval; otherwise such requests get `403` |
| `MCP_STDIO_TENANT`, `MCP_STDIO_ALLOWED_TENANTS` | Tenant binding of the local stdio MCP transport (default tenant `default`) |
| `OTEL_CONSOLE_EXPORT` | Print OpenTelemetry spans to the console |

### Run the CLI demo

```bash
uv run python -m agent_runtime.demo
# regenerate the transcript report
uv run python -m agent_runtime.demo --write-report reports/demo-run-stub.md
```

### Run the API

```bash
uv run uvicorn agent_runtime.api.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/docs for the interactive docs.

### Run with Docker Compose (API + Redis)

Compose requires `MCP_API_KEYS` and `APPROVAL_WEBHOOK_SECRET` (copy `.env.example` to `.env` and replace the placeholder values with your own secrets; the placeholders are not safe to expose):

```bash
docker compose up --build
```

### Run the MCP server

```bash
# stdio
uv run python -m agent_runtime.mcp_server.cli --transport stdio
# streamable HTTP (also accepts --transport sse)
uv run python -m agent_runtime.mcp_server.cli --transport streamable-http --port 8001
```

The API also mounts an authenticated MCP endpoint at `/mcp`. Every MCP tool call and every `/runs` request runs as the tenant its API key is bound to; asking for another tenant fails with `TenantAccessDeniedError` (MCP) or `403` (API) unless that key lists the tenant as allowed. Tenant and session ids must match `^[A-Za-z0-9_-]{1,64}$`.

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Provider, model and calibrated escalation threshold |
| GET | `/metrics` | Prometheus exposition (structured-output counters and violation rate) |
| POST | `/runs` | Run the supervisor workflow for a task; may pause for human approval. Needs `Authorization: Bearer <key>` or `X-API-Key`; the tenant comes from the key (a body `tenant_id` for another tenant gets `403`). Loop or max-step failures return `409` |
| GET | `/runs/{run_id}` | Fetch a persisted run for the caller's tenant (404 if unknown or owned by another tenant) |
| POST | `/approvals/webhook` | Approve or reject a paused run (`X-Webhook-Secret` required; `409` if already decided, including concurrent decisions) |
| GET | `/approvals/pending` | Pending approvals in priority order, plus buffered low-priority count (`X-Webhook-Secret` required) |
| POST | `/approvals/flush-batch` | Flush buffered low-priority requests as one digest (`X-Webhook-Secret` required) |
| GET | `/approvals/audit` | Approval audit entries (`X-Webhook-Secret` required) |
| - | `/mcp` | Mounted MCP streamable HTTP app (Bearer or `X-API-Key` auth) |

## Project structure

```text
.
├── src/agent_runtime/
│   ├── api/            FastAPI app
│   ├── orchestration/  supervisor, workers, loop guard, consensus, schemas
│   ├── structured/     repair loop, schema registry, metrics, regression replay
│   ├── memory/         short-term, vector store, episodic, tenant ACLs, compression
│   ├── embeddings/     local and remote embedders
│   ├── llm/            provider abstraction (fake, OpenAI-compatible, Ollama)
│   ├── mcp_server/     MCP server, client, security, CLI
│   ├── hitl/           calibration, queue, workflow, notifier, audit
│   ├── telemetry/      OpenTelemetry tracing
│   ├── config.py
│   └── demo.py         end-to-end CLI demo
├── tests/              pytest suite and fixtures
├── scripts/            benchmark, calibration and regression scripts
├── data/               labeled datasets used by the scripts
├── reports/            generated reports
├── docs/               ADRs, postmortems, evidence matrix, images
├── Dockerfile
└── docker-compose.yml
```

## Testing

```bash
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy src
uv run pytest -v
```

The live Redis integration test is marked `integration` and runs only with a reachable Redis. CI runs it against a `redis:7-alpine` service.

```bash
REDIS_URL=redis://localhost:6379/0 uv run pytest -v -m integration
```

Regenerate the reports:

```bash
uv run python scripts/benchmark_memory.py
uv run python scripts/calibrate_escalation.py
uv run python scripts/run_structured_regression.py
```

## Results

Numbers below are copied from the files in [reports/](reports/).

**Memory retrieval** ([memory-benchmark.md](reports/memory-benchmark.md)): 40 facts, 20 queries x 15 rounds = 300 timed queries per embedder. These are real local embedders, not the stub.

| Embedder | Recall@1 | Recall@3 | Recall@5 | MRR | Mean (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `TfidfSvdEmbedder` (dim=32) | 90.00% | 95.00% | 100.00% | 0.9292 | 6.841 | 9.099 |
| `HashingEmbedder` (dim=128) | 50.00% | 65.00% | 80.00% | 0.5992 | 5.337 | 6.649 |

**HITL calibration** ([escalation-calibration.md](reports/escalation-calibration.md)): 100 labeled historical decisions, calibrated threshold `0.75`. TP 52, FP 11, FN 2, TN 35; precision 82.54%, recall 96.30%, F1 0.8889, F2 0.9319, escalation rate 63.00%, total cost 21.00. This is a threshold sweep over labeled JSON data; no model is involved.

**Structured-output regression replay** ([structured-output-regression-stub.md](reports/structured-output-regression-stub.md)): generated with the deterministic `FakeLLM` stub and recorded model outputs, so it shows how the pipeline detects breaks, not real model quality.

| Snapshot | Passed | Failed | Violation rate |
|---|---:|---:|---:|
| `baseline-v2.1` | 4/4 | 0 | 0.00% |
| `candidate-v2.2-upgrade` | 1/4 | 3 | 75.00% |

**End-to-end demo** ([demo-run-stub.md](reports/demo-run-stub.md)): generated with `FakeLLM` (`fake-llm-v1`). Highlights: cross-tenant read `beta -> acme` blocked, working memory compressed from 97 to 73 tokens, handoff path `analyst -> reviewer -> analyst -> reviewer`, 6 OpenTelemetry spans sharing one correlation ID, a malformed output repaired on attempt 2 and migrated from schema 1.0, and a paused low-confidence run resumed through `/approvals/webhook`.

## What's real vs stubbed

| Component | Status |
|---|---|
| FastAPI service, Pydantic schemas, `/metrics`, approval webhook | Real. Live ASGI endpoints and `prometheus-client` exposition |
| MCP server and client (`mcp` SDK) | Real. `stdio` subprocess JSON-RPC, streamable HTTP/SSE, Bearer auth, rate limiter, JSONL audit |
| Local embedders, calibration, priority queue, batching, tracing | Real. `scikit-learn` and `numpy` retrieval, threshold sweep on labeled data, `heapq` queue, in-memory OpenTelemetry spans |
| Redis short-term memory and pause/resume | Real `redis.asyncio` client. Local tests use `fakeredis`; CI runs the integration test against `redis:7-alpine`. The API also falls back to `fakeredis` when `REDIS_URL` is unset |
| LLM provider | HTTP adapters (`OpenAICompatibleProvider`, `OllamaProvider`) are tested with `httpx.MockTransport`. The demo, tests and reports use the `FakeLLM` stub, so no real model quality is measured |
| Slack notifier | Real `httpx` client that posts when `SLACK_WEBHOOK_URL` is set and is a no-op otherwise; mocked in offline tests |
| Approval queue, low-priority batcher, approval audit list | In-process only. The priority queue, the batcher buffer and the in-memory audit list are not durable and are lost on restart (only `PausedRunState` and the approval index live in Redis; the JSONL audit file is append-only on local disk). Decisions are claimed atomically in Redis so concurrent approvals run the action once |
| "Resume" of a paused run | Updates the stored run record and calls the configured `ResumeExecutor` (by default a stub that echoes the action). It does not restart or continue a real agent run |
| `POST /runs` | Uses canned payloads: with the default `FakeLLM` the structured analysis is a fixed template and worker confidences are hard-coded, so the confidence that drives escalation is not model-derived. `confidence_override` exists only behind a demo/test flag |
| Calibration and benchmark data | `data/historical_confidence.json` and `data/memory_benchmark_facts.json` are hand-written synthetic datasets, and the calibration and retrieval numbers are evaluated in-sample (no held-out split), so they demonstrate the method rather than real-world performance |

## Documentation

- [Skills evidence matrix](docs/skills-evidence.md): maps each capability to code, tests, commands and reports
- Architecture decision records:
  - [0001 LLM and embedding abstraction](docs/adr/0001-llm-and-embedding-abstraction.md)
  - [0002 Multi-agent routing and loop guard](docs/adr/0002-multi-agent-routing-and-loop-guard.md)
  - [0003 Memory partitioning and compression](docs/adr/0003-memory-partitioning-and-compression.md)
  - [0004 MCP transport, auth and versioning](docs/adr/0004-mcp-transport-auth-and-versioning.md)
  - [0005 HITL calibration and fatigue prevention](docs/adr/0005-hitl-calibration-and-fatigue-prevention.md)
- [Handoff failure postmortem](docs/postmortems/handoff-failure-postmortem.md)
- [Structured-output postmortem template](docs/templates/structured-output-postmortem-template.md)
- [MCP versioning and deprecation policy](docs/mcp-versioning.md)

## License

[MIT](LICENSE)
