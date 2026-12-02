"""LLM provider interface and shared message/response models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field


class LLMProviderError(RuntimeError):
    """Raised when an LLM backend fails or returns an invalid payload."""


class LLMMessage(BaseModel):
    """A single chat message passed to an LLM provider."""

    role: str
    content: str


class LLMResponse(BaseModel):
    """Normalized response returned by any LLMProvider."""

    content: str
    model: str
    provider: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    raw: dict[str, Any] = Field(default_factory=dict)


class LLMProvider(ABC):
    """Abstract interface for deterministic stub and real HTTP LLM adapters."""

    provider_name: str = "abstract"
    model_name: str = "unknown"

    @abstractmethod
    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Generate a completion for the given message history."""
