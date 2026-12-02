# ADR-0004: Official MCP SDK Transports, Auth, Rate Limiting, and Versioning

## Status
Accepted

## Context
Tool and resource exposure must follow the Model Context Protocol (`mcp` 2.x Python SDK) across both local `stdio` subprocesses and authenticated HTTP/SSE transports, with auditable security controls.

## Decision
1. Build on `mcp.server.mcpserver.MCPServer` and `mcp.ClientSession` (`src/agent_runtime/mcp_server/`).
2. Keep `stdio` logging strictly on `sys.stderr` so JSON-RPC frames on `sys.stdout` are never corrupted.
3. Wrap streamable HTTP and SSE apps with `BearerAuthASGIMiddleware`, propagating the resolved `caller_id` via `ContextVar` to a shared `_run_audited` wrapper that enforces `TokenBucketRateLimiter` and writes JSONL audit entries (`who`, `tool`, `tool_version`, `args_hash`, `status`, `latency_ms`, `deprecated`).
4. Version tools explicitly (`search_knowledge` v2.0 alongside deprecated `search_knowledge_v1` v1.0) and expose version metadata at `runtime://server/version`.

## Consequences
- Unauthenticated HTTP/SSE calls are rejected at the ASGI boundary (`401`) and audited.
- Agents invoke tools identically over `stdio` or HTTP using official `ClientSession`.
