"""Quorum-based consensus voting with partial-failure isolation."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import Any

from agent_runtime.orchestration.schemas import ConsensusDecision, Vote
from agent_runtime.orchestration.workers import ConsensusVoterWorker


class ConsensusEngine:
    """Collects parallel votes from independent agents and resolves weighted consensus."""

    def __init__(self, *, min_quorum: int = 2, tie_fallback: str = "escalate") -> None:
        if min_quorum < 1:
            raise ValueError("min_quorum must be >= 1")
        self.min_quorum = min_quorum
        self.tie_fallback = tie_fallback

    async def decide(
        self,
        proposal: str,
        voters: Sequence[ConsensusVoterWorker],
        *,
        context: dict[str, Any] | None = None,
    ) -> ConsensusDecision:
        """Run all voters concurrently, isolating exceptions into `failed_voters`."""
        raw_results = await asyncio.gather(
            *(voter.vote(proposal, context) for voter in voters),
            return_exceptions=True,
        )

        votes: list[Vote] = []
        failed_voters: dict[str, str] = {}
        weighted_scores: dict[str, float] = {}

        for voter, outcome in zip(voters, raw_results, strict=True):
            if isinstance(outcome, BaseException):
                failed_voters[voter.name] = f"{type(outcome).__name__}: {outcome}"
                continue
            votes.append(outcome)
            weighted_scores[outcome.choice] = round(
                weighted_scores.get(outcome.choice, 0.0) + outcome.confidence,
                4,
            )

        quorum_met = len(votes) >= self.min_quorum
        if not quorum_met or not weighted_scores:
            return ConsensusDecision(
                decision=self.tie_fallback,
                votes=votes,
                failed_voters=failed_voters,
                quorum_met=False,
                weighted_scores=weighted_scores,
                confidence=0.0,
            )

        ranked = sorted(weighted_scores.items(), key=lambda item: item[1], reverse=True)
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return ConsensusDecision(
                decision=self.tie_fallback,
                votes=votes,
                failed_voters=failed_voters,
                quorum_met=True,
                weighted_scores=weighted_scores,
                confidence=0.5,
            )

        winning_choice, winning_weight = ranked[0]
        total_weight = sum(weighted_scores.values())
        return ConsensusDecision(
            decision=winning_choice,
            votes=votes,
            failed_voters=failed_voters,
            quorum_met=True,
            weighted_scores=weighted_scores,
            confidence=round(winning_weight / total_weight, 4) if total_weight > 0 else 0.0,
        )
