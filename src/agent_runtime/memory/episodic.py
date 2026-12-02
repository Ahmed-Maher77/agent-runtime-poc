"""Episodic memory storing timestamped event logs with semantic + recency retrieval."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from agent_runtime.embeddings import Embedder, HashingEmbedder, cosine_similarity
from agent_runtime.memory.tenant import TenantAccessController, TenantContext


class EpisodicEvent(BaseModel):
    """A timestamped operational event in an agent's episodic log."""

    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    tenant_id: str
    session_id: str
    actor: str
    event_type: str
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] = Field(default_factory=list)


class ScoredEvent(BaseModel):
    """Episodic event with semantic similarity and blended score."""

    event: EpisodicEvent
    similarity: float
    score: float


class EpisodicMemory:
    """Tenant-partitioned timestamped event log with semantic search."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        access_controller: TenantAccessController | None = None,
    ) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.acl = access_controller or TenantAccessController()
        self._events: dict[str, list[EpisodicEvent]] = {}

    def record_event(
        self,
        ctx: TenantContext,
        *,
        tenant_id: str,
        session_id: str,
        actor: str,
        event_type: str,
        content: str,
        timestamp: datetime | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EpisodicEvent:
        """Append a timestamped event into `tenant_id`'s episodic partition."""
        self.acl.authorize_write(ctx, tenant_id)
        event = EpisodicEvent(
            tenant_id=tenant_id,
            session_id=session_id,
            actor=actor,
            event_type=event_type,
            content=content,
            timestamp=timestamp or datetime.now(UTC),
            metadata=metadata or {},
            embedding=self.embedder.embed_query(content),
        )
        partition = self._events.setdefault(tenant_id, [])
        partition.append(event)
        partition.sort(key=lambda e: e.timestamp)
        return event

    def list_events(
        self,
        ctx: TenantContext,
        tenant_id: str,
        *,
        session_id: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> list[EpisodicEvent]:
        """List chronological events for `tenant_id` within an optional time window."""
        self.acl.authorize_read(ctx, tenant_id)
        events = list(self._events.get(tenant_id, []))
        if session_id is not None:
            events = [e for e in events if e.session_id == session_id]
        if since is not None:
            events = [e for e in events if e.timestamp >= since]
        if until is not None:
            events = [e for e in events if e.timestamp <= until]
        return events

    def search_events(
        self,
        ctx: TenantContext,
        tenant_id: str,
        query: str,
        *,
        top_k: int = 5,
        since: datetime | None = None,
        until: datetime | None = None,
        recency_weight: float = 0.15,
    ) -> list[ScoredEvent]:
        """Retrieve events ranked by semantic similarity + optional recency boost."""
        candidates = self.list_events(ctx, tenant_id, since=since, until=until)
        if not candidates:
            return []

        q_vec = self.embedder.embed_query(query)
        newest_ts = max(e.timestamp.timestamp() for e in candidates)
        oldest_ts = min(e.timestamp.timestamp() for e in candidates)
        span = max(1.0, newest_ts - oldest_ts)

        scored: list[ScoredEvent] = []
        for event in candidates:
            sim = cosine_similarity(q_vec, event.embedding)
            recency_norm = (event.timestamp.timestamp() - oldest_ts) / span
            combined = (1.0 - recency_weight) * sim + recency_weight * recency_norm
            scored.append(
                ScoredEvent(
                    event=event,
                    similarity=round(sim, 6),
                    score=round(combined, 6),
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]
