"""Optional Slack incoming-webhook notifier for urgent alerts and low-priority digests."""

from __future__ import annotations

import os
from collections.abc import Mapping

import httpx
from pydantic import BaseModel

from agent_runtime.hitl.queue import ApprovalBatchDigest, ApprovalRequest


class NotificationResult(BaseModel):
    """Outcome of attempting to dispatch a Slack approval notification."""

    delivered: bool
    channel: str = "slack"
    reason: str
    status_code: int | None = None


class SlackNotifier:
    """Posts approval requests or batched digests to a Slack incoming webhook if configured."""

    def __init__(
        self,
        webhook_url: str | None = None,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        raw = webhook_url if webhook_url is not None else os.environ.get("SLACK_WEBHOOK_URL")
        self.webhook_url = raw.strip() if raw and raw.strip() else None
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def notify_approval(self, request: ApprovalRequest) -> NotificationResult:
        """Send an immediate Slack message for a single urgent approval request."""
        payload = {
            "text": (
                f"[{request.priority.value.upper()}] Approval required ({request.approval_id}) "
                f"for tenant={request.tenant_id} action={request.action} "
                f"confidence={request.confidence:.2f}: {request.summary}"
            )
        }
        return await self._post(payload)

    async def notify_batch_digest(self, digest: ApprovalBatchDigest) -> NotificationResult:
        """Send one consolidated Slack digest for multiple low-priority requests."""
        lines = [
            f"- `{item.approval_id}` ({item.tenant_id}): {item.action} [conf={item.confidence:.2f}]"
            for item in digest.items
        ]
        payload = {
            "text": (
                f"[LOW-PRIORITY DIGEST {digest.batch_id}] {len(digest.items)} pending approvals:\n"
                + "\n".join(lines)
            )
        }
        return await self._post(payload)

    async def _post(self, payload: Mapping[str, object]) -> NotificationResult:
        if not self.webhook_url:
            return NotificationResult(
                delivered=False,
                reason="SLACK_WEBHOOK_URL not configured",
            )
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds, transport=self._transport
        ) as client:
            resp = await client.post(self.webhook_url, json=payload)
            if 200 <= resp.status_code < 300:
                return NotificationResult(
                    delivered=True,
                    reason="ok",
                    status_code=resp.status_code,
                )
            return NotificationResult(
                delivered=False,
                reason=f"Slack webhook returned HTTP {resp.status_code}",
                status_code=resp.status_code,
            )
