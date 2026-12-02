"""Multi-tenant isolation primitives and role-based access control checks."""

from __future__ import annotations

from pydantic import BaseModel, Field


class TenantAccessDeniedError(PermissionError):
    """Raised when a principal attempts an unauthorized cross-tenant or role operation."""


class TenantContext(BaseModel):
    """Caller identity, active tenant scope, and permitted roles."""

    tenant_id: str
    principal_id: str
    roles: frozenset[str] = Field(default_factory=lambda: frozenset({"reader", "writer"}))
    allowed_tenants: frozenset[str] = Field(default_factory=frozenset)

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
