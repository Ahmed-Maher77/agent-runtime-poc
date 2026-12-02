"""Official MCP ClientSession wrapper and orchestration AgentWorker adapter."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from agent_runtime.orchestration.schemas import HandoffEnvelope, WorkerResult
from agent_runtime.orchestration.workers import AgentWorker


def _extract_text_content(result: Any) -> str:
    parts: list[str] = []
    for item in getattr(result, "content", []):
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(str(text))
    return "\n".join(parts)


class AgentMCPClient:
    """Client session helper connecting agents to MCP servers over stdio or streamable HTTP."""

    def __init__(
        self,
        *,
        audit_log_path: str | None = None,
        rate_limit_requests: int | None = None,
    ) -> None:
        self.audit_log_path = audit_log_path
        self.rate_limit_requests = rate_limit_requests

    @asynccontextmanager
    async def connect_stdio(self) -> AsyncIterator[ClientSession]:
        """Spawn the local MCP server subprocess over stdio and yield an initialized session."""
        env = dict(os.environ)
        if self.audit_log_path:
            env["MCP_AUDIT_LOG_PATH"] = self.audit_log_path
        if self.rate_limit_requests is not None:
            env["MCP_RATE_LIMIT_REQUESTS"] = str(self.rate_limit_requests)

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "agent_runtime.mcp_server.cli", "--transport", "stdio"],
            env=env,
        )
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            yield session

    @asynccontextmanager
    async def connect_streamable_http(
        self,
        url: str,
        *,
        bearer_token: str,
        transport: httpx2.AsyncBaseTransport | None = None,
    ) -> AsyncIterator[ClientSession]:
        """Connect to an authenticated streamable HTTP MCP endpoint."""
        headers = {"Authorization": f"Bearer {bearer_token}"}
        async with (
            httpx2.AsyncClient(headers=headers, transport=transport) as client,
            streamable_http_client(url, http_client=client) as streams,
        ):
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session

    @staticmethod
    async def call_tool_json(
        session: ClientSession,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Call an MCP tool and parse its JSON text payload."""
        result = await session.call_tool(tool_name, arguments)
        raw_text = _extract_text_content(result)
        if getattr(result, "is_error", False) or getattr(result, "isError", False):
            raise RuntimeError(f"MCP tool {tool_name!r} returned error: {raw_text}")
        parsed = json.loads(raw_text)
        if not isinstance(parsed, dict):
            raise TypeError(
                f"Expected dict from MCP tool {tool_name!r}, got {type(parsed).__name__}"
            )
        return parsed


class MCPToolWorker(AgentWorker):
    """Specialist AgentWorker that invokes MCP tools through an initialized ClientSession."""

    def __init__(
        self,
        name: str = "mcp_knowledge",
        *,
        client: AgentMCPClient | None = None,
        tenant_id: str = "default",
    ) -> None:
        self.name = name
        self.capabilities = "Query knowledge base and policy via official MCP ClientSession"
        self.client = client or AgentMCPClient()
        self.tenant_id = tenant_id

    async def handle(self, envelope: HandoffEnvelope) -> WorkerResult:
        query = str(envelope.payload.get("query", envelope.task))
        tenant_id = str(envelope.payload.get("tenant_id", self.tenant_id))
        risk_score = float(envelope.payload.get("risk_score", 0.3))

        async with self.client.connect_stdio() as session:
            kb_data = await self.client.call_tool_json(
                session,
                "search_knowledge",
                {"query": query, "tenant_id": tenant_id, "top_k": 2},
            )
            policy_data = await self.client.call_tool_json(
                session,
                "evaluate_policy",
                {"action": envelope.task, "risk_score": risk_score},
            )

        return WorkerResult(
            agent=self.name,
            status="ok",
            output={"knowledge": kb_data, "policy": policy_data},
            confidence=0.92,
            next_agent=envelope.payload.get("then_route_to"),
            handoff_id=envelope.handoff_id,
        )
