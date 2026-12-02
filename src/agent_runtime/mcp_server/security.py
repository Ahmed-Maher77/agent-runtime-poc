"""MCP authentication, rate limiting, and JSONL audit logging."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

CURRENT_CALLER: ContextVar[str] = ContextVar("mcp_current_caller", default="stdio-local")


class RateLimitExceededError(RuntimeError):
    """Raised when an authenticated caller exceeds its MCP rate limit."""


class APIKeyStore:
    """Validates Bearer or X-API-Key credentials and resolves caller identity (`who`)."""

    def __init__(self, key_to_caller: dict[str, str] | None = None) -> None:
        self._keys = dict(key_to_caller or {"dev-key-1": "demo-agent"})

    def resolve_caller(
        self,
        *,
        authorization: str | None = None,
        api_key: str | None = None,
    ) -> str | None:
        token: str | None = None
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        elif api_key:
            token = api_key.strip()
        if not token:
            return None
        return self._keys.get(token)


class TokenBucketRateLimiter:
    """Per-caller sliding-window rate limiter."""

    def __init__(
        self,
        *,
        max_requests: int = 30,
        window_seconds: float = 60.0,
        clock: Any = time.monotonic,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._clock = clock
        self._history: dict[str, deque[float]] = {}

    def check(self, caller_id: str) -> tuple[bool, int]:
        """Return `(allowed, remaining)` for `caller_id`."""
        now = float(self._clock())
        bucket = self._history.setdefault(caller_id, deque())
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False, 0
        bucket.append(now)
        return True, self.max_requests - len(bucket)


class MCPAuditEntry(BaseModel):
    """Structured JSONL audit record for every MCP invocation or auth rejection."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    who: str
    tool: str
    tool_version: str
    args_hash: str
    status: str
    latency_ms: float = Field(ge=0.0)
    deprecated: bool = False
    detail: str | None = None


def hash_args(args: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of tool arguments (no raw secrets logged)."""
    canonical = json.dumps(args, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class MCPAuditLogger:
    """Append-only JSONL audit logger for MCP tool invocations."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = log_path
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: list[MCPAuditEntry] = []

    def record(
        self,
        *,
        who: str,
        tool: str,
        tool_version: str,
        args: dict[str, Any],
        status: str,
        latency_ms: float,
        deprecated: bool = False,
        detail: str | None = None,
    ) -> MCPAuditEntry:
        entry = MCPAuditEntry(
            who=who,
            tool=tool,
            tool_version=tool_version,
            args_hash=hash_args(args),
            status=status,
            latency_ms=round(latency_ms, 3),
            deprecated=deprecated,
            detail=detail,
        )
        self.entries.append(entry)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(entry.model_dump_json() + "\n")
        return entry
