# MCP Server Versioning and Deprecation Policy

- **Server Name:** `agent-runtime-mcp`
- **Current Server Version:** `2.0.0`
- **Protocol SDK:** Official `mcp` Python SDK (`mcp.server.mcpserver.MCPServer`)
- **Supported Transports:**
  - `stdio` (`python -m agent_runtime.mcp_server.cli --transport stdio`)
  - Streamable HTTP (`/mcp`, ASGI Bearer / `X-API-Key` authentication required)
  - Server-Sent Events (`/mcp/sse`, ASGI Bearer / `X-API-Key` authentication required)

## Tool Versions

| Tool | Version | Status | Notes |
|---|---|---|---|
| `search_knowledge` | `2.0` | Active | Supports `query`, optional `tenant_id` (defaults to the caller's tenant; other tenants are denied unless the key allows them), and `top_k` over `VectorFactStore` |
| `search_knowledge_v1` | `1.0` | Deprecated | Sunset date `2027-06-01`; emits deprecation warning and delegates to `search_knowledge` with `top_k=3` |
| `evaluate_policy` | `2.0` | Active | Deterministic policy gate (`allow`, `require_approval`, `deny`) |
| `record_incident_note` | `2.0` | Active | Appends tenant-scoped operational event to `EpisodicMemory` |

## Versioning & Deprecation Guarantees
1. Runtime metadata and deprecation schedules are exposed programmatically via MCP resource `runtime://server/version`.
2. Deprecated tools remain callable during the deprecation window, return a structured `deprecation_notice` field in their JSON payload, and emit `deprecated=true` in the JSONL audit log (`who`, `tool`, `args_hash`, `status`, `latency_ms`).
3. Breaking argument or response changes introduce a new tool version rather than silently mutating active contracts.
