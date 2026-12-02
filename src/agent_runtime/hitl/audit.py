"""Immutable JSONL audit log for human approval decisions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field


class ApprovalAuditEntry(BaseModel):
    """Audit record capturing approval timestamps and approver identity."""

    audit_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    approval_id: str
    run_id: str
    tenant_id: str
    action: str
    priority: str
    confidence: float
    decision: str
    approver_id: str
    comment: str = ""
    requested_at: datetime
    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ApprovalAuditLog:
    """Append-only JSONL approval audit log."""

    def __init__(self, log_path: Path | None = None) -> None:
        self.log_path = log_path
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.entries: list[ApprovalAuditEntry] = []

    def record(self, entry: ApprovalAuditEntry) -> ApprovalAuditEntry:
        self.entries.append(entry)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(entry.model_dump_json() + "\n")
        return entry

    def list_entries(self) -> list[ApprovalAuditEntry]:
        return list(self.entries)
