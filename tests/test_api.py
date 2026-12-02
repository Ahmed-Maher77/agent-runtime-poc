"""Tests for FastAPI endpoints: health, metrics, runs, approval webhook, auth, and audit."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import fakeredis.aioredis
import httpx

from agent_runtime.api import create_app
from agent_runtime.config import RuntimeSettings
from agent_runtime.llm import FakeLLM
from agent_runtime.orchestration import (
    CallableWorker,
    HandoffEnvelope,
    Supervisor,
    VisitedStateRegistry,
    WorkerResult,
)
from agent_runtime.structured import StructuredOutputMetrics

WEBHOOK_SECRET = "hook-secret-123"  # test-only value
ACME_KEY = {"X-API-Key": "key-acme"}
BETA_KEY = {"X-API-Key": "key-beta"}
HOOK = {"X-Webhook-Secret": WEBHOOK_SECRET}


def _settings(**overrides: object) -> RuntimeSettings:
    base: dict[str, object] = {
        "approval_webhook_secret": WEBHOOK_SECRET,
        "mcp_api_keys": "key-acme:acme-agent:acme,key-beta:beta-agent:beta",
        "enable_demo_confidence_override": True,
    }
    base.update(overrides)
    return RuntimeSettings(_env_file=None, **base)  # type: ignore[arg-type]


@asynccontextmanager
async def _client(
    tmp_path: Path,
    settings: RuntimeSettings,
    *,
    supervisor: Supervisor | None = None,
) -> AsyncIterator[httpx.AsyncClient]:
    redis_client = fakeredis.aioredis.FakeRedis()
    app = create_app(
        settings=settings,
        redis_client=redis_client,
        llm=FakeLLM(),
        metrics=StructuredOutputMetrics(),
        audit_dir=tmp_path / "logs",
        supervisor=supervisor,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client,
    ):
        yield client
    await redis_client.aclose()


async def test_fastapi_run_pause_webhook_resume_and_metrics(tmp_path: Path) -> None:
    async with _client(tmp_path, _settings()) as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # High confidence completes immediately
        high_resp = await client.post(
            "/runs",
            headers=ACME_KEY,
            json={
                "tenant_id": "acme",
                "session_id": "s-high",
                "task": "Check service latency",
                "confidence_override": 0.92,
            },
        )
        assert high_resp.status_code == 200
        assert high_resp.json()["status"] == "completed"

        # Low confidence pauses and persists
        low_resp = await client.post(
            "/runs",
            headers=ACME_KEY,
            json={
                "tenant_id": "acme",
                "session_id": "s-low",
                "task": "Restart primary cache node",
                "confidence_override": 0.50,
                "priority": "critical",
            },
        )
        assert low_resp.status_code == 200
        paused = low_resp.json()
        assert paused["status"] == "paused"
        approval_id = paused["approval_id"]
        run_id = paused["run_id"]

        # Secret guard on webhook
        bad_secret = await client.post(
            "/approvals/webhook",
            headers={"X-Webhook-Secret": "wrong"},
            json={
                "approval_id": approval_id,
                "decision": "approved",
                "approver_id": "alice",
            },
        )
        assert bad_secret.status_code == 403
        missing_secret = await client.post(
            "/approvals/webhook",
            json={"approval_id": approval_id, "decision": "approved", "approver_id": "alice"},
        )
        assert missing_secret.status_code == 403

        # X-Approver-Id, when sent, must match the payload approver
        mismatch = await client.post(
            "/approvals/webhook",
            headers={**HOOK, "X-Approver-Id": "mallory"},
            json={"approval_id": approval_id, "decision": "approved", "approver_id": "alice"},
        )
        assert mismatch.status_code == 403

        # Valid webhook resumes run
        ok_hook = await client.post(
            "/approvals/webhook",
            headers={**HOOK, "X-Approver-Id": "alice@example.com"},
            json={
                "approval_id": approval_id,
                "decision": "approved",
                "approver_id": "alice@example.com",
                "comment": "LGTM",
            },
        )
        assert ok_hook.status_code == 200
        assert ok_hook.json()["status"] == "completed"
        assert ok_hook.json()["approver_id"] == "alice@example.com"

        # A second decision on the same approval is a conflict
        again = await client.post(
            "/approvals/webhook",
            headers=HOOK,
            json={"approval_id": approval_id, "decision": "approved", "approver_id": "bob"},
        )
        assert again.status_code == 409

        # Persisted state queryable at GET /runs/{run_id}
        fetched = await client.get(f"/runs/{run_id}", headers=ACME_KEY)
        assert fetched.status_code == 200
        assert fetched.json()["status"] == "completed"

        # Audit log reflects approval
        audit = await client.get("/approvals/audit", headers=HOOK)
        assert audit.status_code == 200
        assert len(audit.json()["entries"]) == 1
        assert audit.json()["entries"][0]["approver_id"] == "alice@example.com"

        # Prometheus /metrics endpoint returns structured output metrics
        metrics_resp = await client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "structured_output_violation_rate" in metrics_resp.text


async def test_approval_endpoints_fail_closed_without_secret(tmp_path: Path) -> None:
    async with _client(tmp_path, _settings(approval_webhook_secret=None)) as client:
        webhook = await client.post(
            "/approvals/webhook",
            json={"approval_id": "x", "decision": "approved", "approver_id": "a"},
        )
        assert webhook.status_code == 503
        # Even an attacker-supplied empty/guessed header must not bypass it
        guessed = await client.post(
            "/approvals/webhook",
            headers={"X-Webhook-Secret": ""},
            json={"approval_id": "x", "decision": "approved", "approver_id": "a"},
        )
        assert guessed.status_code == 503
        assert (await client.get("/approvals/pending")).status_code == 503
        assert (await client.get("/approvals/audit")).status_code == 503
        assert (await client.post("/approvals/flush-batch")).status_code == 503


async def test_approval_read_and_flush_endpoints_require_secret(tmp_path: Path) -> None:
    async with _client(tmp_path, _settings()) as client:
        for method, path in [
            ("GET", "/approvals/pending"),
            ("GET", "/approvals/audit"),
            ("POST", "/approvals/flush-batch"),
        ]:
            no_header = await client.request(method, path)
            assert no_header.status_code == 403, path
            wrong = await client.request(method, path, headers={"X-Webhook-Secret": "wrong"})
            assert wrong.status_code == 403, path
            ok = await client.request(method, path, headers=HOOK)
            assert ok.status_code == 200, path


async def test_confidence_override_disabled_by_default(tmp_path: Path) -> None:
    async with _client(tmp_path, _settings(enable_demo_confidence_override=False)) as client:
        blocked = await client.post(
            "/runs",
            headers=ACME_KEY,
            json={"task": "Restart cache", "confidence_override": 0.99},
        )
        assert blocked.status_code == 403
        assert "confidence_override" in blocked.json()["detail"]

        # Without the override the worker-reported confidence drives the (completed) run.
        normal = await client.post("/runs", headers=ACME_KEY, json={"task": "Check latency"})
        assert normal.status_code == 200
        assert normal.json()["status"] == "completed"


async def test_runs_require_authentication(tmp_path: Path) -> None:
    async with _client(tmp_path, _settings()) as client:
        assert (await client.post("/runs", json={"task": "t"})).status_code == 401
        bad = await client.post("/runs", headers={"X-API-Key": "nope"}, json={"task": "t"})
        assert bad.status_code == 401
        assert (await client.get("/runs/whatever")).status_code == 401
        bearer = await client.post(
            "/runs", headers={"Authorization": "Bearer key-acme"}, json={"task": "t"}
        )
        assert bearer.status_code == 200


async def test_runs_fail_closed_when_no_api_keys_configured(tmp_path: Path) -> None:
    async with _client(tmp_path, _settings(mcp_api_keys="")) as client:
        assert (await client.post("/runs", headers=ACME_KEY, json={"task": "t"})).status_code == 401


async def test_api_denies_cross_tenant_run_creation_and_reads(tmp_path: Path) -> None:
    async with _client(tmp_path, _settings()) as client:
        # Key bound to tenant acme cannot create a run for tenant beta
        denied = await client.post(
            "/runs", headers=ACME_KEY, json={"tenant_id": "beta", "task": "Read beta secrets"}
        )
        assert denied.status_code == 403

        # Omitted tenant defaults to the authenticated tenant
        own = await client.post("/runs", headers=ACME_KEY, json={"task": "Check latency"})
        assert own.status_code == 200
        assert own.json()["tenant_id"] == "acme"
        run_id = own.json()["run_id"]

        # Another tenant's key gets 404 for that run, the owner gets 200
        assert (await client.get(f"/runs/{run_id}", headers=BETA_KEY)).status_code == 404
        assert (await client.get(f"/runs/{run_id}", headers=ACME_KEY)).status_code == 200

        # Malformed tenant / session ids are rejected at the boundary
        bad_tenant = await client.post(
            "/runs", headers=ACME_KEY, json={"tenant_id": "acme:evil", "task": "t"}
        )
        assert bad_tenant.status_code == 422
        bad_session = await client.post(
            "/runs", headers=ACME_KEY, json={"session_id": "a:b", "task": "t"}
        )
        assert bad_session.status_code == 422


async def test_api_key_with_extra_allowed_tenant_can_cross_only_that_tenant(
    tmp_path: Path,
) -> None:
    settings = _settings(mcp_api_keys="key-multi:multi-agent:acme|beta")
    async with _client(tmp_path, settings) as client:
        headers = {"X-API-Key": "key-multi"}
        ok = await client.post("/runs", headers=headers, json={"tenant_id": "beta", "task": "t"})
        assert ok.status_code == 200
        assert ok.json()["tenant_id"] == "beta"
        no = await client.post("/runs", headers=headers, json={"tenant_id": "gamma", "task": "t"})
        assert no.status_code == 403


async def test_runs_map_loop_and_max_step_errors_to_409(tmp_path: Path) -> None:
    async def echo_back(env: HandoffEnvelope) -> WorkerResult:
        return WorkerResult(
            agent="analyst",
            status="ok",
            output={"unchanged": True},
            next_agent="analyst",
            handoff_id=env.handoff_id,
        )

    looping = Supervisor(
        workers=[CallableWorker("analyst", "loops", echo_back)],
        loop_guard=VisitedStateRegistry(ttl_seconds=30.0),
        max_steps=10,
    )
    async with _client(tmp_path, _settings(), supervisor=looping) as client:
        resp = await client.post("/runs", headers=ACME_KEY, json={"task": "loop forever"})
        assert resp.status_code == 409
        assert resp.json()["detail"]["error"] == "loop_detected"

    async def forward(env: HandoffEnvelope) -> WorkerResult:
        return WorkerResult(
            agent="analyst",
            status="ok",
            output={"counter": int(env.payload.get("counter", 0)) + 1},
            next_agent="analyst",
            handoff_id=env.handoff_id,
        )

    stepping = Supervisor(workers=[CallableWorker("analyst", "steps", forward)], max_steps=3)
    async with _client(tmp_path, _settings(), supervisor=stepping) as client:
        resp = await client.post("/runs", headers=ACME_KEY, json={"task": "count"})
        assert resp.status_code == 409
        assert resp.json()["detail"]["error"] == "max_steps_exceeded"
