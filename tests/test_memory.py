"""Tests for S09-P2 and S09-P3 memory architecture."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import fakeredis.aioredis
import pytest

from agent_runtime.embeddings import TfidfSvdEmbedder
from agent_runtime.llm import LLMMessage
from agent_runtime.memory import (
    EpisodicMemory,
    SessionMessage,
    SessionState,
    ShortTermMemory,
    TenantAccessDeniedError,
    TenantContext,
    VectorFactStore,
    WorkingMemoryCompressor,
    total_tokens,
)


async def test_short_term_memory_roundtrip_and_ttl_expiry() -> None:
    redis_client = fakeredis.aioredis.FakeRedis()
    stm = ShortTermMemory(redis_client, default_ttl_seconds=60.0)
    ctx = TenantContext(tenant_id="acme", principal_id="agent-1")

    state = SessionState(
        tenant_id="acme",
        session_id="sess-1",
        messages=[SessionMessage(role="user", content="Check Redis latency")],
        variables={"step": 2, "region": "eu-west-1"},
    )
    key = await stm.save_session(ctx, state, ttl_seconds=0.2)
    assert key == "tenant:acme:stm:sess-1"

    loaded = await stm.load_session(ctx, "acme", "sess-1")
    assert loaded is not None
    assert loaded.variables == {"step": 2, "region": "eu-west-1"}
    assert loaded.messages[0].content == "Check Redis latency"

    await asyncio.sleep(0.3)
    expired = await stm.load_session(ctx, "acme", "sess-1")
    assert expired is None
    await redis_client.aclose()


async def test_multi_tenant_isolation_and_role_acl() -> None:
    redis_client = fakeredis.aioredis.FakeRedis()
    stm = ShortTermMemory(redis_client)
    vector_store = VectorFactStore()
    episodic = EpisodicMemory()

    acme_ctx = TenantContext(tenant_id="acme", principal_id="acme-worker")
    beta_ctx = TenantContext(tenant_id="beta", principal_id="beta-worker")
    readonly_ctx = TenantContext(
        tenant_id="acme",
        principal_id="acme-reader",
        roles=frozenset({"reader"}),
    )

    await stm.save_session(acme_ctx, SessionState(tenant_id="acme", session_id="s1"))
    vector_store.add_fact(
        acme_ctx,
        fact_id="f-acme",
        tenant_id="acme",
        text="ACME secret internal API shard topology",
    )
    vector_store.add_fact(
        beta_ctx,
        fact_id="f-beta",
        tenant_id="beta",
        text="BETA payroll configuration details",
    )
    episodic.record_event(
        acme_ctx,
        tenant_id="acme",
        session_id="s1",
        actor="analyst",
        event_type="triage",
        content="ACME outage investigated",
    )

    # Cross-tenant reads & writes must fail cleanly
    with pytest.raises(TenantAccessDeniedError):
        await stm.load_session(beta_ctx, "acme", "s1")
    with pytest.raises(TenantAccessDeniedError):
        vector_store.search(beta_ctx, "acme", "shard topology")
    with pytest.raises(TenantAccessDeniedError):
        vector_store.add_fact(beta_ctx, fact_id="x", tenant_id="acme", text="tamper")
    with pytest.raises(TenantAccessDeniedError):
        episodic.search_events(beta_ctx, "acme", "outage")

    # Read-only caller cannot mutate tenant partitions
    with pytest.raises(TenantAccessDeniedError):
        vector_store.add_fact(readonly_ctx, fact_id="ro", tenant_id="acme", text="blocked")
    assert len(vector_store.search(readonly_ctx, "acme", "shard topology")) == 1
    assert all(
        hit.fact.tenant_id == "acme" for hit in vector_store.search(acme_ctx, "acme", "payroll")
    )
    await redis_client.aclose()


def test_vector_and_episodic_semantic_retrieval() -> None:
    corpus = [
        "Redis connection pool exhausted during Black Friday checkout traffic",
        "Kubernetes pod restarted due to OOMKill memory threshold",
        "PostgreSQL deadlock triggered by concurrent refund batch",
        "TLS certificate automated renewal completed via cert-manager",
    ]
    embedder = TfidfSvdEmbedder(dim=16).fit(corpus)
    ctx = TenantContext(tenant_id="ops", principal_id="ops-agent")

    vstore = VectorFactStore(embedder=embedder)
    vstore.add_facts(ctx, "ops", [(f"f{i}", "infra", txt) for i, txt in enumerate(corpus)])
    hits = vstore.search(ctx, "ops", "checkout Redis pool exhaustion", top_k=2)
    assert hits[0].fact.fact_id == "f0"

    episodic = EpisodicMemory(embedder=embedder)
    t0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    episodic.record_event(
        ctx,
        tenant_id="ops",
        session_id="inc-1",
        actor="monitor",
        event_type="alert",
        content=corpus[1],
        timestamp=t0,
    )
    episodic.record_event(
        ctx,
        tenant_id="ops",
        session_id="inc-1",
        actor="analyst",
        event_type="finding",
        content=corpus[0],
        timestamp=t0 + timedelta(minutes=15),
    )
    episodic.record_event(
        ctx,
        tenant_id="ops",
        session_id="inc-1",
        actor="reviewer",
        event_type="resolution",
        content=corpus[3],
        timestamp=t0 + timedelta(minutes=30),
    )

    window_events = episodic.list_events(
        ctx,
        "ops",
        since=t0 + timedelta(minutes=10),
        until=t0 + timedelta(minutes=20),
    )
    assert len(window_events) == 1
    assert window_events[0].actor == "analyst"

    sem_hits = episodic.search_events(ctx, "ops", "Redis pool exhaustion during checkout", top_k=2)
    assert sem_hits[0].event.actor == "analyst"


def test_working_memory_compression_enforces_token_budget() -> None:
    compressor = WorkingMemoryCompressor(max_tokens=110, keep_recent=2)
    history = [
        LLMMessage(role="system", content="You are a concise SRE incident assistant."),
        LLMMessage(
            role="user",
            content=(
                "Turn 1: check database replication lag across primary and standby nodes "
                "in us-east-1."
            ),
        ),
        LLMMessage(
            role="assistant",
            content=(
                "Turn 1 result: replication lag peaked at 42 seconds because of a "
                "long-running analytical query."
            ),
        ),
        LLMMessage(
            role="user",
            content=(
                "Turn 2: inspect Redis cluster memory fragmentation and eviction rate "
                "across checkout shards."
            ),
        ),
        LLMMessage(
            role="assistant",
            content=(
                "Turn 2 result: fragmentation ratio is 1.18 and zero keys were evicted "
                "in the last hour."
            ),
        ),
        LLMMessage(role="user", content="Turn 3: verify TLS expiry on public ingress endpoints."),
        LLMMessage(
            role="assistant", content="Turn 3 result: all certificates valid for more than 45 days."
        ),
    ]
    assert total_tokens(history) > 110
    compressed = compressor.compress(history)
    assert total_tokens(compressed) <= 110
    assert compressed[0].role == "system"
    assert compressed[-1].content == history[-1].content
    assert any("[Working Memory Summary]" in m.content for m in compressed)

    # Tight budget test still strictly enforced
    tight = WorkingMemoryCompressor(max_tokens=40, keep_recent=1).compress(history)
    assert total_tokens(tight) <= 40


@pytest.mark.parametrize(
    "bad_id",
    ["a:b", "a*", "../x", "a b", "", "x" * 65, "t\nx", "tenant:evil:stm:other"],
)
async def test_identifier_validation_blocks_redis_key_injection(bad_id: str) -> None:
    with pytest.raises(ValueError):
        TenantContext(tenant_id=bad_id, principal_id="agent")
    with pytest.raises(ValueError):
        TenantContext(tenant_id="acme", principal_id="agent", allowed_tenants=frozenset({bad_id}))
    with pytest.raises(ValueError):
        ShortTermMemory.build_key(bad_id, "sess")
    with pytest.raises(ValueError):
        ShortTermMemory.build_key("acme", bad_id)

    redis_client = fakeredis.aioredis.FakeRedis()
    stm = ShortTermMemory(redis_client)
    ctx = TenantContext(tenant_id="acme", principal_id="agent")
    with pytest.raises(ValueError):
        await stm.load_session(ctx, "acme", bad_id)
    await redis_client.aclose()


def test_identifier_validation_accepts_normal_ids() -> None:
    assert ShortTermMemory.build_key("acme-1", "sess_42") == "tenant:acme-1:stm:sess_42"
