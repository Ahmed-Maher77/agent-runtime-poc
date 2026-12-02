"""FastAPI service exposing agent runs, Prometheus metrics, HITL approval webhooks, and MCP HTTP."""

from __future__ import annotations

import hmac
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import fakeredis.aioredis
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from pydantic import BaseModel, Field
from redis.asyncio import Redis

from agent_runtime.config import RuntimeSettings
from agent_runtime.hitl import (
    ApprovalAuditLog,
    ApprovalWorkflowManager,
    Priority,
    SlackNotifier,
    calibrate_threshold,
    load_historical_samples,
)
from agent_runtime.llm import FakeLLM, LLMMessage, LLMProvider, build_llm_from_env
from agent_runtime.mcp_server import (
    APIKeyStore,
    MCPAuditLogger,
    Principal,
    TokenBucketRateLimiter,
    build_authenticated_mcp_http_app,
    build_mcp_bundle,
)
from agent_runtime.memory import (
    EpisodicMemory,
    ShortTermMemory,
    TenantAccessController,
    TenantAccessDeniedError,
    TenantContext,
    VectorFactStore,
)
from agent_runtime.orchestration import (
    AnalystWorker,
    LoopDetectedError,
    MaxStepsExceededError,
    ResearchWorker,
    ReviewerWorker,
    Supervisor,
)
from agent_runtime.structured import (
    AgentAnalysisV2,
    StructuredOutputMetrics,
    StructuredOutputRunner,
    build_default_registry,
)
from agent_runtime.telemetry import TracingManager

_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class RunRequest(BaseModel):
    """Input payload for `POST /runs`.

    `tenant_id` is optional and defaults to the authenticated principal's tenant; a different
    tenant is rejected unless the principal's key explicitly allows it.

    `confidence_override` is a test/demo-only escape hatch. It is rejected with 403 unless the
    server runs with `ENABLE_DEMO_CONFIDENCE_OVERRIDE=true` and must stay off in production,
    because it lets a caller skip human approval.
    """

    tenant_id: str | None = Field(default=None, pattern=_ID_PATTERN)
    session_id: str = Field(default="default-session", pattern=_ID_PATTERN)
    task: str
    confidence_override: float | None = Field(default=None, ge=0.0, le=1.0)
    priority: Priority = Priority.NORMAL
    payload: dict[str, Any] = Field(default_factory=dict)


class ApprovalWebhookPayload(BaseModel):
    """Human decision payload sent to `POST /approvals/webhook`.

    `approver_id` is asserted by the authenticated caller that holds the webhook secret; the
    service does not verify it against an identity provider. If the caller also sends an
    `X-Approver-Id` header it must match this field.
    """

    approval_id: str
    decision: Literal["approved", "rejected"]
    approver_id: str
    comment: str = ""


def require_principal(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
    x_api_key: Annotated[str | None, Header()] = None,
) -> Principal:
    """Authenticate the caller with the same Bearer / X-API-Key store used by the MCP server."""
    store: APIKeyStore = request.app.state.api_keys
    principal = store.resolve_principal(authorization=authorization, api_key=x_api_key)
    if principal is None:
        raise HTTPException(
            status_code=401,
            detail="Unauthorized: valid Bearer token or X-API-Key required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


def require_approval_secret(
    request: Request,
    x_webhook_secret: Annotated[str | None, Header()] = None,
) -> None:
    """Fail closed: 503 when no secret is configured, 403 when the header does not match."""
    secret: str | None = request.app.state.settings.approval_webhook_secret
    if not secret:
        raise HTTPException(
            status_code=503,
            detail="Approval endpoints disabled: APPROVAL_WEBHOOK_SECRET is not configured",
        )
    if x_webhook_secret is None or not hmac.compare_digest(
        x_webhook_secret.encode("utf-8"), secret.encode("utf-8")
    ):
        raise HTTPException(status_code=403, detail="Invalid webhook secret")


PrincipalDep = Annotated[Principal, Depends(require_principal)]
ApprovalAuthDep = Annotated[None, Depends(require_approval_secret)]


def _resolve_calibrated_threshold(data_path: Path | None = None) -> float:
    candidate = data_path or (
        Path(__file__).resolve().parents[3] / "data" / "historical_confidence.json"
    )
    if candidate.exists():
        samples = load_historical_samples(candidate)
        return calibrate_threshold(samples).threshold
    return 0.75


def create_app(
    *,
    settings: RuntimeSettings | None = None,
    redis_client: Redis[Any] | None = None,
    llm: LLMProvider | None = None,
    metrics: StructuredOutputMetrics | None = None,
    slack_notifier: SlackNotifier | None = None,
    audit_dir: Path | None = None,
    supervisor: Supervisor | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    cfg = settings or RuntimeSettings()
    resolved_audit_dir = audit_dir or Path(cfg.audit_log_dir)
    resolved_audit_dir.mkdir(parents=True, exist_ok=True)

    if redis_client is not None:
        redis = redis_client
        owns_redis = False
    elif cfg.redis_url:
        redis = Redis.from_url(cfg.redis_url)
        owns_redis = True
    else:
        redis = fakeredis.aioredis.FakeRedis()
        owns_redis = True

    resolved_llm = llm or build_llm_from_env(cfg)
    resolved_metrics = metrics or StructuredOutputMetrics()
    tracing = TracingManager(console_export=cfg.otel_console_export)
    vector_store = VectorFactStore()
    episodic_memory = EpisodicMemory()
    stm = ShortTermMemory(redis)
    threshold = _resolve_calibrated_threshold()

    api_keys = APIKeyStore(cfg.parse_mcp_api_keys())
    acl = TenantAccessController()
    mcp_bundle = build_mcp_bundle(
        vector_store=vector_store,
        episodic_memory=episodic_memory,
        api_keys=api_keys,
        rate_limiter=TokenBucketRateLimiter(
            max_requests=cfg.mcp_rate_limit_requests,
            window_seconds=cfg.mcp_rate_limit_window_seconds,
        ),
        audit_logger=MCPAuditLogger(resolved_audit_dir / "mcp_audit.jsonl"),
    )
    mcp_http_app = build_authenticated_mcp_http_app(mcp_bundle, transport="streamable-http")

    resolved_supervisor = supervisor or Supervisor(
        workers=[
            ResearchWorker(),
            AnalystWorker(route_to_reviewer=True),
            ReviewerWorker(),
        ],
        llm=resolved_llm if not isinstance(resolved_llm, FakeLLM) else None,
        tracing=tracing,
    )
    structured_runner = StructuredOutputRunner(
        resolved_llm,
        metrics=resolved_metrics,
        registry=build_default_registry(),
    )
    hitl = ApprovalWorkflowManager(
        redis,
        threshold=threshold,
        notifier=slack_notifier or SlackNotifier(cfg.slack_webhook_url),
        audit_log=ApprovalAuditLog(resolved_audit_dir / "approval_audit.jsonl"),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        async with mcp_bundle.server.session_manager.run():
            yield
        if owns_redis:
            close_fn = getattr(redis, "aclose", None)
            if close_fn is not None:
                await close_fn()

    app = FastAPI(
        title="Agent Runtime POC",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.mount("/mcp", mcp_http_app)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "llm_provider": resolved_llm.provider_name,
            "llm_model": resolved_llm.model_name,
            "calibrated_threshold": hitl.threshold,
        }

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        payload, content_type = resolved_metrics.render_prometheus()
        return Response(content=payload, media_type=content_type)

    @app.post("/runs")
    async def create_run(req: RunRequest, principal: PrincipalDep) -> dict[str, Any]:
        ctx = principal.tenant_context()
        tenant_id = req.tenant_id or principal.tenant_id
        try:
            acl.authorize_write(ctx, tenant_id)
        except TenantAccessDeniedError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if req.confidence_override is not None and not cfg.enable_demo_confidence_override:
            raise HTTPException(
                status_code=403,
                detail="confidence_override is disabled (test/demo-only setting)",
            )

        correlation_id = uuid.uuid4().hex[:12]
        try:
            orch = await resolved_supervisor.run(
                req.task,
                initial_agent="analyst",
                payload=req.payload,
                correlation_id=correlation_id,
            )
        except LoopDetectedError as exc:
            raise HTTPException(
                status_code=409, detail={"error": "loop_detected", "message": str(exc)}
            ) from exc
        except MaxStepsExceededError as exc:
            raise HTTPException(
                status_code=409, detail={"error": "max_steps_exceeded", "message": str(exc)}
            ) from exc
        confidence = (
            req.confidence_override
            if req.confidence_override is not None
            else float(orch.worker_results[-1].confidence if orch.worker_results else 0.85)
        )

        # Record structured output sample when FakeLLM is scripted or using default payload
        analysis_payload = (
            '{"schema_version": "2.0", '
            f'"summary": "Completed workflow for {req.task[:80]}", '
            '"severity": "medium", '
            f'"confidence": {confidence:.2f}, '
            '"actions": [{"description": "Verify mitigation telemetry", "priority": "medium"}]}'
        )
        sample_llm = (
            FakeLLM(responses=[analysis_payload])
            if isinstance(resolved_llm, FakeLLM)
            else resolved_llm
        )
        sample_runner = StructuredOutputRunner(
            sample_llm,
            metrics=resolved_metrics,
            registry=build_default_registry(),
        )
        structured = await sample_runner.generate_structured(
            [LLMMessage(role="user", content=req.task)],
            AgentAnalysisV2,
            schema_name="AgentAnalysis",
            target_version="2.0",
        )

        episodic_memory.record_event(
            ctx,
            tenant_id=tenant_id,
            session_id=req.session_id,
            actor="supervisor",
            event_type="run_evaluated",
            content=f"Task '{req.task}' evaluated at confidence={confidence:.2f}",
        )

        state = await hitl.evaluate_or_pause(
            tenant_id=tenant_id,
            session_id=req.session_id,
            correlation_id=correlation_id,
            action=req.task,
            summary=structured.value.summary,
            confidence=confidence,
            priority=req.priority,
            payload={"orchestration": orch.final_output, "analysis": structured.value.model_dump()},
        )
        await stm.save_session(
            ctx,
            state=await _build_session_state(
                stm, ctx, tenant_id, req, state.approval_id, state.run_id
            ),
        )
        return state.model_dump(mode="json")

    @app.get("/runs/{run_id}")
    async def get_run(run_id: str, principal: PrincipalDep) -> dict[str, Any]:
        state = await hitl.get_run(run_id)
        # 404 (not 403) for other tenants' runs so run ids cannot be probed across tenants.
        if state is None or not principal.tenant_context().can_access_tenant(state.tenant_id):
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return state.model_dump(mode="json")

    @app.post("/approvals/webhook")
    async def approval_webhook(
        payload: ApprovalWebhookPayload,
        _auth: ApprovalAuthDep,
        x_approver_id: Annotated[str | None, Header()] = None,
    ) -> dict[str, Any]:
        if x_approver_id is not None and x_approver_id != payload.approver_id:
            raise HTTPException(
                status_code=403, detail="X-Approver-Id does not match payload approver_id"
            )
        try:
            updated = await hitl.handle_decision(
                payload.approval_id,
                decision=payload.decision,
                approver_id=payload.approver_id,
                comment=payload.comment,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return updated.model_dump(mode="json")

    @app.get("/approvals/pending")
    async def pending_approvals(_auth: ApprovalAuthDep) -> dict[str, Any]:
        ordered = hitl.priority_queue.list_ordered()
        return {
            "pending": [item.model_dump(mode="json") for item in ordered],
            "low_priority_buffered": hitl.low_batcher.pending_count,
        }

    @app.post("/approvals/flush-batch")
    async def flush_low_priority_batch(_auth: ApprovalAuthDep) -> dict[str, Any]:
        digest = await hitl.flush_low_priority_batch()
        if digest is None:
            return {"flushed": False, "count": 0}
        return {"flushed": True, "digest": digest.model_dump(mode="json")}

    @app.get("/approvals/audit")
    async def approval_audit(_auth: ApprovalAuthDep) -> dict[str, Any]:
        return {
            "entries": [e.model_dump(mode="json") for e in hitl.audit_log.list_entries()],
        }

    # Expose internals on app.state for direct inspection in tests/demos
    app.state.hitl = hitl
    app.state.settings = cfg
    app.state.api_keys = api_keys
    app.state.metrics = resolved_metrics
    app.state.structured_runner = structured_runner
    app.state.tracing = tracing
    app.state.mcp_bundle = mcp_bundle
    return app


async def _build_session_state(
    stm: ShortTermMemory,
    ctx: TenantContext,
    tenant_id: str,
    req: RunRequest,
    approval_id: str | None,
    run_id: str,
) -> Any:
    from agent_runtime.memory import SessionMessage, SessionState

    existing = await stm.load_session(ctx, tenant_id, req.session_id)
    messages = list(existing.messages) if existing else []
    messages.append(SessionMessage(role="user", content=req.task))
    return SessionState(
        tenant_id=tenant_id,
        session_id=req.session_id,
        messages=messages,
        variables={"last_run_id": run_id},
        pending_approval_id=approval_id,
    )


app = create_app()
