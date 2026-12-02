"""Redis-backed short-term session memory with TTL expiry and tenant partitioning."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field
from redis.asyncio import Redis

from agent_runtime.memory.tenant import (
    TenantAccessController,
    TenantContext,
    validate_identifier,
)


class SessionMessage(BaseModel):
    """A single turn persisted inside a short-term session."""

    role: str
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SessionState(BaseModel):
    """Serializable per-session short-term state."""

    tenant_id: str
    session_id: str
    messages: list[SessionMessage] = Field(default_factory=list)
    variables: dict[str, Any] = Field(default_factory=dict)
    pending_approval_id: str | None = None
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ShortTermMemory:
    """Tenant-namespaced Redis short-term session store with TTL enforcement."""

    def __init__(
        self,
        redis_client: Redis[Any],
        *,
        default_ttl_seconds: float = 3600.0,
        access_controller: TenantAccessController | None = None,
    ) -> None:
        self.redis = redis_client
        self.default_ttl_seconds = default_ttl_seconds
        self.acl = access_controller or TenantAccessController()

    @staticmethod
    def build_key(tenant_id: str, session_id: str) -> str:
        validate_identifier(tenant_id, "tenant_id")
        validate_identifier(session_id, "session_id")
        return f"tenant:{tenant_id}:stm:{session_id}"

    async def save_session(
        self,
        ctx: TenantContext,
        state: SessionState,
        *,
        ttl_seconds: float | None = None,
    ) -> str:
        """Serialize and store SessionState in Redis with TTL expiry."""
        self.acl.authorize_write(ctx, state.tenant_id)
        ttl = self.default_ttl_seconds if ttl_seconds is None else ttl_seconds
        if ttl <= 0:
            raise ValueError("ttl_seconds must be positive")
        state.updated_at = datetime.now(UTC)
        key = self.build_key(state.tenant_id, state.session_id)
        payload = state.model_dump_json()
        px_ms = max(1, int(round(ttl * 1000)))
        if px_ms < 1000 or not float(ttl).is_integer():
            await self.redis.set(key, payload, px=px_ms)
        else:
            await self.redis.set(key, payload, ex=int(ttl))
        return key

    async def load_session(
        self,
        ctx: TenantContext,
        tenant_id: str,
        session_id: str,
    ) -> SessionState | None:
        """Load SessionState from Redis if present and not expired."""
        self.acl.authorize_read(ctx, tenant_id)
        key = self.build_key(tenant_id, session_id)
        raw = await self.redis.get(key)
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return SessionState.model_validate_json(raw)

    async def delete_session(
        self,
        ctx: TenantContext,
        tenant_id: str,
        session_id: str,
    ) -> bool:
        """Delete a session key from Redis."""
        self.acl.authorize_write(ctx, tenant_id)
        key = self.build_key(tenant_id, session_id)
        deleted = await self.redis.delete(key)
        return bool(deleted)

    async def get_ttl_ms(
        self,
        ctx: TenantContext,
        tenant_id: str,
        session_id: str,
    ) -> int:
        """Return remaining TTL in milliseconds (-2 if missing, -1 if persistent)."""
        self.acl.authorize_read(ctx, tenant_id)
        key = self.build_key(tenant_id, session_id)
        return int(await self.redis.pttl(key))
