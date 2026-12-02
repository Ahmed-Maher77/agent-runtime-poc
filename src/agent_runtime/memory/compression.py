"""Working-memory compression under an enforced token budget."""

from __future__ import annotations

import math
from collections.abc import Sequence

from agent_runtime.llm import LLMMessage


def estimate_tokens(text: str) -> int:
    """Deterministic lightweight token count estimator (~4 chars or word count)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(len(stripped.split()), math.ceil(len(stripped) / 4))


def total_tokens(messages: Sequence[LLMMessage]) -> int:
    """Total estimated tokens across messages including minimal role framing overhead."""
    return sum(estimate_tokens(m.content) + 4 for m in messages)


def _truncate_to_token_budget(text: str, token_budget: int) -> str:
    if token_budget <= 0:
        return ""
    words = text.split()
    if estimate_tokens(text) <= token_budget:
        return text
    # Binary search on word slice, then character slice if a single word is huge
    lo, hi = 0, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid])
        if mid < len(words) and candidate:
            candidate = f"{candidate} ..."
        if estimate_tokens(candidate) <= token_budget:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    if best:
        return best
    char_limit = max(1, token_budget * 3)
    return text[:char_limit]


class WorkingMemoryCompressor:
    """Compresses conversation history so `total_tokens(output) <= max_tokens`."""

    def __init__(self, max_tokens: int, *, keep_recent: int = 2) -> None:
        if max_tokens < 16:
            raise ValueError("max_tokens must be >= 16")
        if keep_recent < 1:
            raise ValueError("keep_recent must be >= 1")
        self.max_tokens = max_tokens
        self.keep_recent = keep_recent

    def compress(self, messages: Sequence[LLMMessage]) -> list[LLMMessage]:
        """Return a compressed message list strictly within `self.max_tokens`."""
        msg_list = list(messages)
        if not msg_list or total_tokens(msg_list) <= self.max_tokens:
            return msg_list

        system_msgs = [m for m in msg_list if m.role == "system"]
        non_system = [m for m in msg_list if m.role != "system"]

        recent = (
            non_system[-self.keep_recent :] if len(non_system) > self.keep_recent else non_system
        )
        older = non_system[: max(0, len(non_system) - len(recent))]

        compressed: list[LLMMessage] = []
        if system_msgs:
            sys_budget = max(8, self.max_tokens // 3 - 4)
            sys_text = system_msgs[0].content
            if estimate_tokens(sys_text) > sys_budget:
                sys_text = _truncate_to_token_budget(sys_text, sys_budget)
            compressed.append(LLMMessage(role="system", content=sys_text))

        if older:
            bullets: list[str] = []
            for turn in older:
                snippet = " ".join(turn.content.split())
                if len(snippet) > 90:
                    snippet = f"{snippet[:87]}..."
                bullets.append(f"- {turn.role}: {snippet}")
            summary_body = "[Working Memory Summary]\n" + "\n".join(bullets)
            compressed.append(LLMMessage(role="system", content=summary_body))

        compressed.extend(recent)

        # Enforce hard budget by shrinking summary first, then dropping oldest recent turns
        while total_tokens(compressed) > self.max_tokens:
            summary_idx = next(
                (
                    i
                    for i, m in enumerate(compressed)
                    if m.role == "system" and m.content.startswith("[Working Memory Summary]")
                ),
                None,
            )
            if summary_idx is not None:
                overage = total_tokens(compressed) - self.max_tokens
                current_tokens = estimate_tokens(compressed[summary_idx].content)
                new_budget = current_tokens - overage - 2
                if new_budget >= 8:
                    compressed[summary_idx] = LLMMessage(
                        role="system",
                        content=_truncate_to_token_budget(
                            compressed[summary_idx].content, new_budget
                        ),
                    )
                    continue
                compressed.pop(summary_idx)
                continue

            # Drop oldest non-system message if still over budget
            drop_idx = next((i for i, m in enumerate(compressed) if m.role != "system"), None)
            if drop_idx is not None and len(compressed) > 1:
                compressed.pop(drop_idx)
                continue

            # Last resort: truncate the single remaining message to fit
            last = compressed[-1]
            avail = max(4, self.max_tokens - total_tokens(compressed[:-1]) - 4)
            compressed[-1] = LLMMessage(
                role=last.role,
                content=_truncate_to_token_budget(last.content, avail),
            )
            break

        return compressed
