"""MCP authentication, rate limiting, and JSONL audit logging."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import time
from collections import deque
from collections.abc import Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from agent_runtime.memory.tenant import TenantContext, validate_identifier


@dataclass(frozen=True)
class Principal:
    """Authenticated caller bound to a home tenant and optional extra allowed tenants."""

    caller_id: str
    tenant_id: str
    allowed_tenants: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        validate_identifier(self.tenant_id, "tenant_id")
        for tenant in self.allowed_tenants:
            validate_identifier(tenant, "allowed tenant")

    def tenant_context(self) -> TenantContext:
        """Build the TenantContext enforced by every memory/vector/episodic store call."""
        return TenantContext(
            tenant_id=self.tenant_id,
            principal_id=self.caller_id,
            allowed_tenants=self.allowed_tenants,
        )


def stdio_principal() -> Principal:
    """Principal for the local stdio transport (trusted parent process, still tenant-bound).

    The tenant defaults to ``default``; override with ``MCP_STDIO_TENANT`` and
    ``MCP_STDIO_ALLOWED_TENANTS`` (comma-separated).
    """
    extra = {
        t.strip() for t in os.environ.get("MCP_STDIO_ALLOWED_TENANTS", "").split(",") if t.strip()
    }
    return Principal(
        caller_id="stdio-local",
        tenant_id=os.environ.get("MCP_STDIO_TENANT", "default"),
        allowed_tenants=frozenset(extra),
    )


CURRENT_PRINCIPAL: ContextVar[Principal | None] = ContextVar("mcp_current_principal", default=None)


def current_principal() -> Principal:
    """Return the authenticated principal for this request (stdio principal if none is set)."""
    principal = CURRENT_PRINCIPAL.get()
    return principal if principal is not None else stdio_principal()


def parse_api_keys(raw: str) -> dict[str, Principal]:
    """Parse ``key:caller:tenant[|tenant2|...]`` entries separated by commas.

    The first tenant is the principal's home tenant; any further tenants are additionally
    allowed. Entries without a tenant are rejected so a key can never be tenant-unbound.
    """
    mapping: dict[str, Principal] = {}
    for raw_entry in raw.split(","):
        entry = raw_entry.strip()
        if not entry:
            continue
        parts = [p.strip() for p in entry.split(":")]
        if len(parts) != 3 or not all(parts):
            raise ValueError("Invalid API key entry; expected 'key:caller:tenant[|tenant2...]'")
        token, caller_id, tenants = parts
        tenant_list = [t.strip() for t in tenants.split("|") if t.strip()]
        if not tenant_list:
            raise ValueError("Invalid API key entry; at least one tenant is required")
        mapping[token] = Principal(
            caller_id=caller_id,
            tenant_id=tenant_list[0],
            allowed_tenants=frozenset(tenant_list[1:]),
        )
    return mapping


class RateLimitExceededError(RuntimeError):
    """Raised when an authenticated caller exceeds its MCP rate limit."""


class APIKeyStore:
    """Validates Bearer or X-API-Key credentials and resolves caller identity (`who`)."""

    def __init__(self, keys: Mapping[str, Principal] | None = None) -> None:
        # No default keys: an empty store rejects every request (fail closed).
        self._keys: dict[str, Principal] = dict(keys or {})

    def __len__(self) -> int:
        return len(self._keys)

    def resolve_principal(
        self,
        *,
        authorization: str | None = None,
        api_key: str | None = None,
    ) -> Principal | None:
        token: str | None = None
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization[7:].strip()
        elif api_key:
            token = api_key.strip()
        if not token:
            return None
        found: Principal | None = None
        for known, principal in self._keys.items():
            # Compare against every key in constant time per key to avoid prefix timing leaks.
            if hmac.compare_digest(known.encode("utf-8"), token.encode("utf-8")):
                found = principal
        return found

    def resolve_caller(
        self,
        *,
        authorization: str | None = None,
        api_key: str | None = None,
    ) -> str | None:
        principal = self.resolve_principal(authorization=authorization, api_key=api_key)
        return principal.caller_id if principal else None


class AuthFailureLogLimiter:
    """Samples auth-failure audit lines so unauthenticated traffic cannot flood the log."""

    def __init__(
        self,
        *,
        max_per_window: int = 5,
        window_seconds: float = 60.0,
        clock: Any = time.monotonic,
    ) -> None:
        self.max_per_window = max_per_window
        self.window_seconds = window_seconds
        self._clock = clock
        self._window_start: float | None = None
        self._logged = 0
        self._suppressed = 0

    def should_log(self) -> tuple[bool, int]:
        """Return `(log_it, suppressed_since_last_logged_line)`."""
        now = float(self._clock())
        if self._window_start is None or now - self._window_start >= self.window_seconds:
            self._window_start = now
            self._logged = 0
        if self._logged < self.max_per_window:
            self._logged += 1
            suppressed, self._suppressed = self._suppressed, 0
            return True, suppressed
        self._suppressed += 1
        return False, 0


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
