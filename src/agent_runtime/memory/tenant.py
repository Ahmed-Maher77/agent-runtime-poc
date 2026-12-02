"""Multi-tenant isolation primitives and role-based access control checks."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_identifier(value: str, kind: str = "identifier") -> str:
    """Reject ids that could inject Redis key separators or other namespace characters."""
    if not isinstance(value, str) or not _IDENTIFIER_RE.fullmatch(value):
        raise ValueError(f"Invalid {kind}: must match [A-Za-z0-9_-]{{1,64}}")
    return value


class TenantAccessDeniedError(PermissionError):
    """Raised when a principal attempts an unauthorized cross-tenant or role operation."""


class TenantContext(BaseModel):
    """Caller identity, active tenant scope, and permitted roles."""

    tenant_id: str
    principal_id: str
    roles: frozenset[str] = Field(default_factory=lambda: frozenset({"reader", "writer"}))
    allowed_tenants: frozenset[str] = Field(default_factory=frozenset)

    @field_validator("tenant_id")
    @classmethod
    def _check_tenant_id(cls, value: str) -> str:
        return validate_identifier(value, "tenant_id")

    @field_validator("allowed_tenants")
    @classmethod
    def _check_allowed_tenants(cls, value: frozenset[str]) -> frozenset[str]:
        for tenant in value:
            validate_identifier(tenant, "allowed tenant")
        return value

    def can_access_tenant(self, target_tenant_id: str) -> bool:
        if target_tenant_id == self.tenant_id:
            return True
        return target_tenant_id in self.allowed_tenants


class TenantAccessController:
    """Enforces namespace membership and read/write role permissions on every store operation."""

    READ_ROLES = frozenset({"reader", "writer", "admin"})
    WRITE_ROLES = frozenset({"writer", "admin"})

    def authorize_read(self, ctx: TenantContext, target_tenant_id: str) -> None:
        if not ctx.can_access_tenant(target_tenant_id):
            raise TenantAccessDeniedError(
                f"Principal {ctx.principal_id!r} (tenant={ctx.tenant_id!r}) "
                f"denied read access to tenant {target_tenant_id!r}"
            )
        if not (ctx.roles & self.READ_ROLES):
            raise TenantAccessDeniedError(
                f"Principal {ctx.principal_id!r} lacks read role for tenant {target_tenant_id!r}"
            )

    def authorize_write(self, ctx: TenantContext, target_tenant_id: str) -> None:
        if not ctx.can_access_tenant(target_tenant_id):
            raise TenantAccessDeniedError(
                f"Principal {ctx.principal_id!r} (tenant={ctx.tenant_id!r}) "
                f"denied write access to tenant {target_tenant_id!r}"
            )
        if not (ctx.roles & self.WRITE_ROLES):
            raise TenantAccessDeniedError(
                f"Principal {ctx.principal_id!r} lacks write role for tenant {target_tenant_id!r}"
            )
