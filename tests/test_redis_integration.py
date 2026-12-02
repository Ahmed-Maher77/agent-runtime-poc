"""Live Redis integration tests (executed in CI against redis:7-alpine when REDIS_URL is set)."""

from __future__ import annotations

import asyncio
import os

import pytest
from redis.asyncio import Redis

from agent_runtime.memory import (
    SessionMessage,
    SessionState,
    ShortTermMemory,
    TenantContext,
)

REDIS_URL = os.environ.get("REDIS_URL")


@pytest.mark.integration
async def test_real_redis_stm_persistence_and_ttl_expiry() -> None:
    if not REDIS_URL:
        pytest.skip("REDIS_URL not configured; skipping live Redis integration test")

    client = Redis.from_url(REDIS_URL)
    try:
        await client.ping()
        stm = ShortTermMemory(client)
        ctx = TenantContext(tenant_id="ci-tenant", principal_id="ci-runner")
        state = SessionState(
            tenant_id="ci-tenant",
            session_id="it-session-1",
            messages=[SessionMessage(role="user", content="live redis ping")],
            variables={"env": "ci"},
        )
        key = await stm.save_session(ctx, state, ttl_seconds=1.0)
        assert key == "tenant:ci-tenant:stm:it-session-1"

        loaded = await stm.load_session(ctx, "ci-tenant", "it-session-1")
        assert loaded is not None
        assert loaded.variables["env"] == "ci"

        ttl_ms = await stm.get_ttl_ms(ctx, "ci-tenant", "it-session-1")
        assert 0 < ttl_ms <= 1000

        await asyncio.sleep(1.2)
        assert await stm.load_session(ctx, "ci-tenant", "it-session-1") is None
    finally:
        await client.aclose()
