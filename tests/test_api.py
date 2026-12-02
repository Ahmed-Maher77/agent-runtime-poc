"""Tests for FastAPI endpoints: health, metrics, runs, approval webhook, and audit."""

from __future__ import annotations

from pathlib import Path

import fakeredis.aioredis
import httpx

from agent_runtime.api import create_app
from agent_runtime.config import RuntimeSettings
from agent_runtime.llm import FakeLLM
from agent_runtime.structured import StructuredOutputMetrics


async def test_fastapi_run_pause_webhook_resume_and_metrics(tmp_path: Path) -> None:
    redis_client = fakeredis.aioredis.FakeRedis()
    settings = RuntimeSettings(approval_webhook_secret="hook-secret-123")
    app = create_app(
        settings=settings,
        redis_client=redis_client,
        llm=FakeLLM(),
        metrics=StructuredOutputMetrics(),
        audit_dir=tmp_path / "logs",
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            # High confidence completes immediately
            high_resp = await client.post(
                "/runs",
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

            # Valid webhook resumes run
            ok_hook = await client.post(
                "/approvals/webhook",
                headers={"X-Webhook-Secret": "hook-secret-123"},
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

            # Persisted state queryable at GET /runs/{run_id}
            fetched = await client.get(f"/runs/{run_id}")
            assert fetched.status_code == 200
            assert fetched.json()["status"] == "completed"

            # Audit log reflects approval
            audit = await client.get("/approvals/audit")
            assert audit.status_code == 200
            assert len(audit.json()["entries"]) == 1
            assert audit.json()["entries"][0]["approver_id"] == "alice@example.com"

            # Prometheus /metrics endpoint returns structured output metrics
            metrics_resp = await client.get("/metrics")
            assert metrics_resp.status_code == 200
            assert "structured_output_violation_rate" in metrics_resp.text

    await redis_client.aclose()
