"""Priority queue and low-priority batcher for HITL alert fatigue prevention."""

from __future__ import annotations

import heapq
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class Priority(StrEnum):
    """Escalation priority levels ordered from most urgent to batchable low priority."""

    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"

    @property
    def rank(self) -> int:
        return {
            Priority.CRITICAL: 0,
            Priority.HIGH: 1,
            Priority.NORMAL: 2,
            Priority.LOW: 3,
        }[self]


class ApprovalRequest(BaseModel):
    """A pending human approval item."""

    approval_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    run_id: str
    tenant_id: str
    action: str
    summary: str
    confidence: float = Field(ge=0.0, le=1.0)
    priority: Priority = Priority.NORMAL
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: str = "pending"


class ApprovalBatchDigest(BaseModel):
    """Single batched digest summarizing multiple low-priority approval requests."""

    batch_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:10])
    items: list[ApprovalRequest]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ApprovalPriorityQueue:
    """Min-heap priority queue ordering CRITICAL -> HIGH -> NORMAL -> LOW, FIFO within rank."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, int, ApprovalRequest]] = []
        self._seq = 0

    def push(self, item: ApprovalRequest) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (item.priority.rank, self._seq, item))

    def pop(self) -> ApprovalRequest | None:
        if not self._heap:
            return None
        _rank, _seq, item = heapq.heappop(self._heap)
        return item

    def list_ordered(self) -> list[ApprovalRequest]:
        return [item for _rank, _seq, item in sorted(self._heap, key=lambda row: (row[0], row[1]))]

    def remove(self, approval_id: str) -> bool:
        before = len(self._heap)
        self._heap = [row for row in self._heap if row[2].approval_id != approval_id]
        heapq.heapify(self._heap)
        return len(self._heap) < before

    def __len__(self) -> int:
        return len(self._heap)


class LowPriorityBatcher:
    """Batches LOW-priority approvals to prevent human alert fatigue."""

    def __init__(
        self,
        *,
        batch_size: int = 5,
        batch_window_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = batch_size
        self.batch_window_seconds = batch_window_seconds
        self._clock = clock
        self._buffer: list[ApprovalRequest] = []
        self._first_added_at: float | None = None

    def add(self, item: ApprovalRequest) -> ApprovalBatchDigest | None:
        """Buffer a LOW-priority request; returns a digest only when batch threshold triggers."""
        now = self._clock()
        if not self._buffer:
            self._first_added_at = now
        self._buffer.append(item)
        window_elapsed = (
            self._first_added_at is not None
            and (now - self._first_added_at) >= self.batch_window_seconds
        )
        if len(self._buffer) >= self.batch_size or window_elapsed:
            return self.flush()
        return None

    def flush(self) -> ApprovalBatchDigest | None:
        """Flush buffered LOW-priority approvals as one digest."""
        if not self._buffer:
            return None
        items = list(self._buffer)
        self._buffer.clear()
        self._first_added_at = None
        return ApprovalBatchDigest(items=items)

    @property
    def pending_count(self) -> int:
        return len(self._buffer)
