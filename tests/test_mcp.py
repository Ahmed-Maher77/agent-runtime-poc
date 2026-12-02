"""Tests for S11-P2/P3 official-SDK MCP server, transports, auth, rate limit, and audit."""

from __future__ import annotations

import json
from pathlib import Path

import httpx2
import pytest

from agent_runtime.mcp_server import (
    AgentMCPClient,
    APIKeyStore,
    MCPAuditLogger,
    MCPToolWorker,
    TokenBucketRateLimiter,
    build_authenticated_mcp_http_app,
    build_mcp_bundle,
)
from agent_runtime.orchestration import Supervisor


async def test_mcp_stdio_session_tools_resources_prompts_and_audit(tmp_path: Path) -> None:
    audit_path = tmp_path / "mcp_stdio_audit.jsonl"
    client = AgentMCPClient(audit_log_path=str(audit_path))

    async with client.connect_stdio() as session:
        tools_res = await session.list_tools()
        tool_names = {t.name for t in tools_res.tools}
        assert {
            "search_knowledge",
            "search_knowledge_v1",
            "evaluate_policy",
            "record_incident_note",
        } <= tool_names

        kb_v2 = await client.call_tool_json(
            session,
            "search_knowledge",
            {"query": "Redis pool exhaustion", "tenant_id": "default", "top_k": 2},
        )
        assert kb_v2["tool_version"] == "2.0"
        assert kb_v2["results"][0]["fact_id"] == "kb-redis-pool"

        kb_v1 = await client.call_tool_json(
            session,
            "search_knowledge_v1",
            {"query": "TLS certificate", "tenant_id": "default"},
        )
        assert kb_v1["tool_version"] == "1.0"
        assert "deprecated" in kb_v1["deprecation_notice"].lower()

        version_res = await session.read_resource("runtime://server/version")
        version_text = getattr(version_res.contents[0], "text", "")
        version_data = json.loads(version_text)
        assert version_data["version"] == "2.0.0"
        assert "search_knowledge_v1" in version_data["deprecations"]

        prompt_res = await session.get_prompt(
            "incident_triage_prompt",
            arguments={"service": "checkout-api", "severity": "high"},
        )
        assert len(prompt_res.messages) >= 1
        assert "checkout-api" in str(prompt_res.messages[0].content)

    assert audit_path.exists()
    entries = [
        json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(entries) == 2
    assert entries[0]["who"] == "stdio-local"
    assert entries[0]["tool"] == "search_knowledge"
    assert len(entries[0]["args_hash"]) == 64
    assert entries[0]["status"] == "ok"
    assert entries[0]["latency_ms"] >= 0.0
    assert entries[1]["tool"] == "search_knowledge_v1"
    assert entries[1]["deprecated"] is True


async def test_mcp_stdio_rate_limiting_logged(tmp_path: Path) -> None:
    audit_path = tmp_path / "mcp_ratelimit_audit.jsonl"
    client = AgentMCPClient(audit_log_path=str(audit_path), rate_limit_requests=2)

    async with client.connect_stdio() as session:
        await client.call_tool_json(
            session, "evaluate_policy", {"action": "scale", "risk_score": 0.2}
        )
        await client.call_tool_json(
            session, "evaluate_policy", {"action": "scale", "risk_score": 0.3}
        )
        with pytest.raises(RuntimeError, match="Rate limit exceeded"):
            await client.call_tool_json(
                session, "evaluate_policy", {"action": "scale", "risk_score": 0.4}
            )

    entries = [
        json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert [e["status"] for e in entries] == ["ok", "ok", "rate_limited"]


async def test_mcp_streamable_http_auth_and_session(tmp_path: Path) -> None:
    audit_path = tmp_path / "mcp_http_audit.jsonl"
    bundle = build_mcp_bundle(
        api_keys=APIKeyStore({"secret-ops-token": "ops-client"}),
        rate_limiter=TokenBucketRateLimiter(max_requests=20, window_seconds=60.0),
        audit_logger=MCPAuditLogger(audit_path),
    )
    asgi_app = build_authenticated_mcp_http_app(bundle, transport="streamable-http")

    # Reject missing or invalid credentials with 401
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=asgi_app),
        base_url="http://127.0.0.1:8000",
    ) as raw_client:
        unauth = await raw_client.post(
            "/", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}
        )
        assert unauth.status_code == 401
        bad_key = await raw_client.post(
            "/",
            headers={"X-API-Key": "wrong-key"},
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        )
        assert bad_key.status_code == 401

    # Valid Bearer token completes full MCP streamable HTTP session
    mcp_client = AgentMCPClient()
    async with (
        bundle.server.session_manager.run(),
        mcp_client.connect_streamable_http(
            "http://127.0.0.1:8000/",
            bearer_token="secret-ops-token",
            transport=httpx2.ASGITransport(app=asgi_app),
        ) as session,
    ):
        policy = await mcp_client.call_tool_json(
            session,
            "evaluate_policy",
            {"action": "restart_redis", "risk_score": 0.6},
        )
        assert policy["decision"] == "require_approval"

    entries = [
        json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line
    ]
    assert entries[0]["status"] == "unauthorized"
    assert entries[-1]["who"] == "ops-client"
    assert entries[-1]["tool"] == "evaluate_policy"
    assert entries[-1]["status"] == "ok"


async def test_supervisor_invokes_mcp_tool_worker(tmp_path: Path) -> None:
    audit_path = tmp_path / "mcp_worker_audit.jsonl"
    worker = MCPToolWorker(client=AgentMCPClient(audit_log_path=str(audit_path)))
    supervisor = Supervisor(workers=[worker])

    result = await supervisor.run(
        "Look up Redis pool mitigation",
        initial_agent="mcp_knowledge",
        payload={"query": "Redis max_connections", "risk_score": 0.25},
        correlation_id="corr-mcp-01",
    )
    assert result.status == "completed"
    assert result.final_output["policy"]["decision"] == "allow"
    assert result.final_output["knowledge"]["results"][0]["fact_id"] == "kb-redis-pool"
