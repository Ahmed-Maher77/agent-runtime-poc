"""Max-step enforcement and TTL-backed visited-state loop detection."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from typing import Any

from redis.asyncio import Redis

_VOLATILE_PAYLOAD_KEYS = frozenset({"handoff_id", "created_at", "trace_context", "step"})


class LoopDetectedError(RuntimeError):
    """Raised when an agent handoff repeats an active visited state within TTL."""


class MaxStepsExceededError(RuntimeError):
    """Raised when an orchestration run exceeds its configured max_steps limit."""


def compute_state_fingerprint(
    target_agent: str,
    task: str,
    payload: dict[str, Any],
) -> str:
    """Hash canonical target_agent, task, and stable payload fields (excluding volatile metadata)."""
    stable_payload = {k: v for k, v in payload.items() if k not in _VOLATILE_PAYLOAD_KEYS}
    canonical = json.dumps(
        {
            "target_agent": target_agent,
            "task": task,
            "payload": stable_payload,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class VisitedStateRegistry:
    """TTL-backed visited-state registry with in-memory or Redis storage."""

    def __init__(
        self,
        *,
        ttl_seconds: float = 30.0,
        redis_client: Redis[Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self.ttl_seconds = ttl_seconds
        self.redis = redis_client
        self._clock = clock
        self._seen: dict[str, float] = {}

    def _evict_expired(self, now: float) -> None:
        expired = [k for k, expires_at in self._seen.items() if expires_at <= now]
        for k in expired:
            del self._seen[k]

    async def check_and_mark(self, correlation_id: str, fingerprint: str) -> bool:
        """Return True if newly marked; False if active within TTL."""
        if self.redis is not None:
            key = f"loop_guard:{correlation_id}:{fingerprint}"
            px_ms = max(1, int(round(self.ttl_seconds * 1000)))
            created = await self.redis.set(key, "1", px=px_ms, nx=True)
            return bool(created)

        now = self._clock()
        self._evict_expired(now)
        scoped_key = f"{correlation_id}:{fingerprint}"
        if scoped_key in self._seen:
            return False
        self._seen[scoped_key] = now + self.ttl_seconds
        return True
