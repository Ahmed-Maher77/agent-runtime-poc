"""Tenant-partitioned vector fact store for long-term semantic retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from agent_runtime.embeddings import Embedder, HashingEmbedder, cosine_similarity
from agent_runtime.memory.tenant import TenantAccessController, TenantContext


class FactRecord(BaseModel):
    """A long-term fact stored inside a tenant partition."""

    fact_id: str
    tenant_id: str
    text: str
    topic: str = "general"
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ScoredFact(BaseModel):
    """Fact paired with its cosine similarity score."""

    fact: FactRecord
    score: float


class VectorFactStore:
    """In-process vector fact store partitioned by tenant with ACL checks."""

    def __init__(
        self,
        embedder: Embedder | None = None,
        *,
        access_controller: TenantAccessController | None = None,
    ) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.acl = access_controller or TenantAccessController()
        self._partitions: dict[str, list[FactRecord]] = {}

    def add_fact(
        self,
        ctx: TenantContext,
        *,
        fact_id: str,
        tenant_id: str,
        text: str,
        topic: str = "general",
        metadata: dict[str, Any] | None = None,
    ) -> FactRecord:
        self.acl.authorize_write(ctx, tenant_id)
        embedding = self.embedder.embed([text])[0]
        record = FactRecord(
            fact_id=fact_id,
            tenant_id=tenant_id,
            text=text,
            topic=topic,
            metadata=metadata or {},
            embedding=embedding,
        )
        self._partitions.setdefault(tenant_id, []).append(record)
        return record

    def add_facts(
        self,
        ctx: TenantContext,
        tenant_id: str,
        items: Sequence[tuple[str, str, str]],
    ) -> list[FactRecord]:
        """Batch-insert `(fact_id, topic, text)` items into a single tenant partition."""
        self.acl.authorize_write(ctx, tenant_id)
        if not items:
            return []
        embeddings = self.embedder.embed([item[2] for item in items])
        partition = self._partitions.setdefault(tenant_id, [])
        records: list[FactRecord] = []
        for (fact_id, topic, text), vec in zip(items, embeddings, strict=True):
            record = FactRecord(
                fact_id=fact_id,
                tenant_id=tenant_id,
                text=text,
                topic=topic,
                embedding=vec,
            )
            partition.append(record)
            records.append(record)
        return records

    def search(
        self,
        ctx: TenantContext,
        tenant_id: str,
        query: str,
        *,
        top_k: int = 5,
        topic: str | None = None,
    ) -> list[ScoredFact]:
        """Retrieve top-k semantically relevant facts from `tenant_id` only."""
        self.acl.authorize_read(ctx, tenant_id)
        candidates = self._partitions.get(tenant_id, [])
        if topic is not None:
            candidates = [c for c in candidates if c.topic == topic]
        if not candidates:
            return []

        q_vec = self.embedder.embed_query(query)
        scored = [
            ScoredFact(fact=rec, score=round(cosine_similarity(q_vec, rec.embedding), 6))
            for rec in candidates
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]

    def list_facts(self, ctx: TenantContext, tenant_id: str) -> list[FactRecord]:
        self.acl.authorize_read(ctx, tenant_id)
        return list(self._partitions.get(tenant_id, []))
