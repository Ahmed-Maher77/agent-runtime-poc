"""Official MCP Python SDK server with tools, resources, prompts, auth, rate limit, and audit."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from agent_runtime.mcp_server.security import (
    CURRENT_PRINCIPAL,
    APIKeyStore,
    AuthFailureLogLimiter,
    MCPAuditLogger,
    TokenBucketRateLimiter,
    current_principal,
)
from agent_runtime.memory import (
    EpisodicMemory,
    TenantAccessDeniedError,
    TenantContext,
    VectorFactStore,
)

SERVER_NAME = "agent-runtime-mcp"
SERVER_VERSION = "2.0.0"

DEPRECATIONS: dict[str, dict[str, str]] = {
    "search_knowledge_v1": {
        "version": "1.0",
        "replacement": "search_knowledge",
        "sunset_date": "2027-06-01",
        "message": "search_knowledge_v1 is deprecated; migrate to search_knowledge (v2.0).",
    }
}


@dataclass
class MCPRuntimeBundle:
    """Groups the MCPServer instance with its backing stores and security services."""

    server: MCPServer
    vector_store: VectorFactStore
    episodic_memory: EpisodicMemory
    api_keys: APIKeyStore
    rate_limiter: TokenBucketRateLimiter
    audit_logger: MCPAuditLogger


def seed_default_knowledge(vector_store: VectorFactStore) -> None:
    """Populate baseline operational facts so stdio/HTTP demos return useful results."""
    ctx = TenantContext(tenant_id="default", principal_id="mcp-bootstrap")
    if vector_store.list_facts(ctx, "default"):
        return
    vector_store.add_facts(
        ctx,
        "default",
        [
            (
                "kb-redis-pool",
                "redis",
                "Increase Redis max_connections to 64 and enable health_check_interval "
                "to stop checkout pool exhaustion.",
            ),
            (
                "kb-tls-renew",
                "security",
                "Renew ingress TLS certificates 30 days early via cert-manager ACME DNS-01.",
            ),
            (
                "kb-hitl-threshold",
                "hitl",
                "Calibrated escalation threshold pauses runs below confidence threshold "
                "and batches low-priority alerts.",
            ),
        ],
    )


def build_mcp_bundle(
    *,
    vector_store: VectorFactStore | None = None,
    episodic_memory: EpisodicMemory | None = None,
    api_keys: APIKeyStore | None = None,
    rate_limiter: TokenBucketRateLimiter | None = None,
    audit_logger: MCPAuditLogger | None = None,
) -> MCPRuntimeBundle:
    """Build an official `mcp.server.mcpserver.MCPServer` wired with security and audit."""
    vstore = vector_store or VectorFactStore()
    seed_default_knowledge(vstore)
    episodic = episodic_memory or EpisodicMemory()
    keys = api_keys or APIKeyStore()  # empty store: HTTP auth fails closed
    limiter = rate_limiter or TokenBucketRateLimiter(max_requests=30, window_seconds=60.0)
    audit = audit_logger or MCPAuditLogger()

    mcp = MCPServer(
        name=SERVER_NAME,
        version=SERVER_VERSION,
        instructions=("Tenant-scoped agent runtime knowledge, policy, and incident memory server."),
    )

    def _run_audited(
        tool_name: str,
        tool_version: str,
        args: dict[str, Any],
        fn: Callable[[], dict[str, Any]],
        *,
        deprecated: bool = False,
    ) -> str:
        caller = current_principal().caller_id
        start = time.perf_counter()
        allowed, _remaining = limiter.check(caller)
        if not allowed:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            audit.record(
                who=caller,
                tool=tool_name,
                tool_version=tool_version,
                args=args,
                status="rate_limited",
                latency_ms=elapsed_ms,
                deprecated=deprecated,
                detail="Rate limit exceeded",
            )
            raise ToolError(f"Rate limit exceeded for caller {caller!r}")

        try:
            result = fn()
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            audit.record(
                who=caller,
                tool=tool_name,
                tool_version=tool_version,
                args=args,
                status="ok",
                latency_ms=elapsed_ms,
                deprecated=deprecated,
            )
            return json.dumps(result)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            audit.record(
                who=caller,
                tool=tool_name,
                tool_version=tool_version,
                args=args,
                status="error",
                latency_ms=elapsed_ms,
                deprecated=deprecated,
                detail=f"{type(exc).__name__}: {exc}",
            )
            if isinstance(exc, TenantAccessDeniedError):
                # ToolError text is returned to the client; other exceptions are masked by the SDK.
                raise ToolError(str(exc)) from exc
            raise

    @mcp.tool(
        name="search_knowledge",
        description="Search tenant-scoped long-term vector knowledge base (v2.0).",
    )
    def search_knowledge(query: str, tenant_id: str | None = None, top_k: int = 3) -> str:
        principal = current_principal()
        target_tenant = tenant_id or principal.tenant_id

        def _exec() -> dict[str, Any]:
            ctx = principal.tenant_context()
            hits = vstore.search(ctx, target_tenant, query, top_k=top_k)
            return {
                "tool_version": "2.0",
                "tenant_id": target_tenant,
                "results": [
                    {
                        "fact_id": h.fact.fact_id,
                        "topic": h.fact.topic,
                        "text": h.fact.text,
                        "score": h.score,
                    }
                    for h in hits
                ],
            }

        return _run_audited(
            "search_knowledge",
            "2.0",
            {"query": query, "tenant_id": target_tenant, "top_k": top_k},
            _exec,
        )

    @mcp.tool(
        name="search_knowledge_v1",
        description="DEPRECATED (v1.0, sunset 2027-06-01): use search_knowledge instead.",
    )
    def search_knowledge_v1(query: str, tenant_id: str | None = None) -> str:
        principal = current_principal()
        target_tenant = tenant_id or principal.tenant_id

        def _exec() -> dict[str, Any]:
            ctx = principal.tenant_context()
            hits = vstore.search(ctx, target_tenant, query, top_k=3)
            return {
                "tool_version": "1.0",
                "deprecation_notice": DEPRECATIONS["search_knowledge_v1"]["message"],
                "sunset_date": DEPRECATIONS["search_knowledge_v1"]["sunset_date"],
                "hits": [{"id": h.fact.fact_id, "text": h.fact.text} for h in hits],
            }

        return _run_audited(
            "search_knowledge_v1",
            "1.0",
            {"query": query, "tenant_id": target_tenant},
            _exec,
            deprecated=True,
        )

    @mcp.tool(
        name="evaluate_policy",
        description="Evaluate an agent action against deterministic runtime safety thresholds.",
    )
    def evaluate_policy(action: str, risk_score: float) -> str:
        def _exec() -> dict[str, Any]:
            if risk_score >= 0.85:
                decision = "deny"
            elif risk_score >= 0.45:
                decision = "require_approval"
            else:
                decision = "allow"
            return {
                "tool_version": "2.0",
                "action": action,
                "risk_score": risk_score,
                "decision": decision,
            }

        return _run_audited(
            "evaluate_policy",
            "2.0",
            {"action": action, "risk_score": risk_score},
            _exec,
        )

    @mcp.tool(
        name="record_incident_note",
        description="Record a timestamped operational note into tenant episodic memory.",
    )
    def record_incident_note(
        summary: str,
        tenant_id: str | None = None,
        severity: str = "medium",
        session_id: str = "mcp-session",
    ) -> str:
        principal = current_principal()
        caller = principal.caller_id
        target_tenant = tenant_id or principal.tenant_id

        def _exec() -> dict[str, Any]:
            ctx = principal.tenant_context()
            event = episodic.record_event(
                ctx,
                tenant_id=target_tenant,
                session_id=session_id,
                actor=caller,
                event_type=f"incident_{severity}",
                content=summary,
            )
            return {
                "tool_version": "2.0",
                "event_id": event.event_id,
                "tenant_id": target_tenant,
                "timestamp": event.timestamp.isoformat(),
            }

        return _run_audited(
            "record_incident_note",
            "2.0",
            {"tenant_id": target_tenant, "summary": summary, "severity": severity},
            _exec,
        )

    @mcp.resource(
        "runtime://server/version",
        name="server_version",
        description="MCP server version, active tools, and deprecation schedule.",
        mime_type="application/json",
    )
    def server_version_resource() -> str:
        return json.dumps(
            {
                "server": SERVER_NAME,
                "version": SERVER_VERSION,
                "tools": {
                    "search_knowledge": "2.0",
                    "search_knowledge_v1": "1.0 (deprecated)",
                    "evaluate_policy": "2.0",
                    "record_incident_note": "2.0",
                },
                "deprecations": DEPRECATIONS,
            }
        )

    @mcp.resource(
        "runtime://policies/escalation",
        name="escalation_policy",
        description="Default risk and confidence escalation policy metadata.",
        mime_type="application/json",
    )
    def escalation_policy_resource() -> str:
        return json.dumps(
            {
                "deny_risk_threshold": 0.85,
                "approval_risk_threshold": 0.45,
                "low_priority_batch_size": 5,
            }
        )

    @mcp.resource(
        "runtime://tenants/{tenant_id}/summary",
        name="tenant_summary",
        description="Fact and episodic event counts for a tenant namespace.",
        mime_type="application/json",
    )
    def tenant_summary_resource(tenant_id: str) -> str:
        ctx = current_principal().tenant_context()
        facts = vstore.list_facts(ctx, tenant_id)
        events = episodic.list_events(ctx, tenant_id)
        return json.dumps(
            {
                "tenant_id": tenant_id,
                "fact_count": len(facts),
                "episodic_event_count": len(events),
            }
        )

    @mcp.prompt(
        name="incident_triage_prompt",
        description="Structured incident triage prompt template for on-call agents.",
    )
    def incident_triage_prompt(service: str, severity: str) -> str:
        return (
            f"Triage {severity} incident on service '{service}'. "
            "First call search_knowledge for known mitigations, evaluate_policy for any "
            "proposed remediation, and return AgentAnalysis v2 JSON."
        )

    @mcp.prompt(
        name="handoff_review_prompt",
        description="Reviewer checklist prompt template for bidirectional agent handoffs.",
    )
    def handoff_review_prompt(task: str, draft: str) -> str:
        return (
            f"Review draft for task '{task}'. "
            "Verify rollback checks and evidence IDs are present.\n"
            f"Draft:\n{draft}"
        )

    return MCPRuntimeBundle(
        server=mcp,
        vector_store=vstore,
        episodic_memory=episodic,
        api_keys=keys,
        rate_limiter=limiter,
        audit_logger=audit,
    )


class BearerAuthASGIMiddleware:
    """ASGI middleware enforcing Bearer or X-API-Key auth on HTTP/SSE MCP transports."""

    def __init__(
        self,
        app: ASGIApp,
        api_keys: APIKeyStore,
        audit_logger: MCPAuditLogger,
        failure_log_limiter: AuthFailureLogLimiter | None = None,
    ) -> None:
        self.app = app
        self.api_keys = api_keys
        self.audit_logger = audit_logger
        self.failure_log_limiter = failure_log_limiter or AuthFailureLogLimiter()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])
        }
        principal = self.api_keys.resolve_principal(
            authorization=headers.get("authorization"),
            api_key=headers.get("x-api-key"),
        )
        if principal is None:
            # Sampled: unauthenticated traffic must not be able to grow the audit log unbounded.
            should_log, suppressed = self.failure_log_limiter.should_log()
            if should_log:
                detail = "Missing or invalid Bearer/API key"
                if suppressed:
                    detail += f" ({suppressed} similar failures suppressed)"
                self.audit_logger.record(
                    who="anonymous",
                    tool="http_transport",
                    tool_version=SERVER_VERSION,
                    args={"path": scope.get("path", "")},
                    status="unauthorized",
                    latency_ms=0.0,
                    detail=detail,
                )
            resp = JSONResponse(
                {"error": "Unauthorized: valid Bearer token or X-API-Key required"},
                status_code=401,
            )
            await resp(scope, receive, send)
            return

        token = CURRENT_PRINCIPAL.set(principal)
        try:
            await self.app(scope, receive, send)
        finally:
            CURRENT_PRINCIPAL.reset(token)


def build_authenticated_mcp_http_app(
    bundle: MCPRuntimeBundle,
    *,
    transport: str = "streamable-http",
) -> ASGIApp:
    """Create a Bearer/API-key protected Starlette ASGI app for streamable HTTP or SSE."""
    inner: Starlette
    if transport == "streamable-http":
        inner = bundle.server.streamable_http_app(
            streamable_http_path="/",
            stateless_http=True,
            json_response=True,
        )
    elif transport == "sse":
        inner = bundle.server.sse_app(sse_path="/sse", message_path="/messages/")
    else:
        raise ValueError(f"Unsupported HTTP MCP transport: {transport}")

    return BearerAuthASGIMiddleware(inner, bundle.api_keys, bundle.audit_logger)
