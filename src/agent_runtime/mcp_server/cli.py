"""CLI entrypoint for launching the MCP server over stdio, streamable-http, or sse."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import uvicorn

from agent_runtime.config import RuntimeSettings
from agent_runtime.mcp_server.security import (
    APIKeyStore,
    MCPAuditLogger,
    TokenBucketRateLimiter,
)
from agent_runtime.mcp_server.server import (
    build_authenticated_mcp_http_app,
    build_mcp_bundle,
)


def main() -> None:
    # CRITICAL for stdio transport: keep stdout strictly reserved for JSON-RPC frames.
    logging.basicConfig(stream=sys.stderr, level=logging.WARNING)

    parser = argparse.ArgumentParser(description="Agent Runtime MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http", "sse"],
        default="stdio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument(
        "--audit-log",
        default=os.environ.get("MCP_AUDIT_LOG_PATH", "runtime_logs/mcp_audit.jsonl"),
    )
    args = parser.parse_args()

    settings = RuntimeSettings()
    api_keys = APIKeyStore(settings.parse_mcp_api_keys())
    if args.transport != "stdio" and len(api_keys) == 0:
        parser.error(
            "MCP_API_KEYS is not configured; refusing to start the HTTP MCP server without "
            "keys (expected 'key:caller:tenant[|tenant2]' pairs)"
        )
    bundle = build_mcp_bundle(
        api_keys=api_keys,
        rate_limiter=TokenBucketRateLimiter(
            max_requests=settings.mcp_rate_limit_requests,
            window_seconds=settings.mcp_rate_limit_window_seconds,
        ),
        audit_logger=MCPAuditLogger(Path(args.audit_log)),
    )

    if args.transport == "stdio":
        bundle.server.run(transport="stdio")
        return

    app = build_authenticated_mcp_http_app(bundle, transport=args.transport)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
