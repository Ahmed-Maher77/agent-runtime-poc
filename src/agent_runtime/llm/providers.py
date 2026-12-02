"""Concrete LLM adapters: OpenAI-compatible HTTP, Ollama, and deterministic FakeLLM."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from typing import Any

import httpx
from pydantic import BaseModel

from agent_runtime.config import RuntimeSettings
from agent_runtime.llm.base import LLMMessage, LLMProvider, LLMProviderError, LLMResponse


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split())) if text.strip() else 0


class OpenAICompatibleProvider(LLMProvider):
    """Async adapter for OpenAI-compatible `/chat/completions` endpoints."""

    provider_name = "openai-compatible"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise LLMProviderError("OPENAI_API_KEY is required for OpenAICompatibleProvider")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": temperature,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "schema": response_schema.model_json_schema(),
                },
            }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        start = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds, transport=self._transport
        ) as client:
            try:
                resp = await client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise LLMProviderError(f"OpenAI-compatible request failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        data = resp.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError(f"Malformed OpenAI-compatible response: {data}") from exc

        usage = data.get("usage", {})
        return LLMResponse(
            content=content,
            model=data.get("model", self.model_name),
            provider=self.provider_name,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=round(elapsed_ms, 3),
            raw=data,
        )


class OllamaProvider(LLMProvider):
    """Async adapter for local or remote Ollama `/api/chat` endpoints."""

    provider_name = "ollama"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "llama3.2",
        timeout_seconds: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if response_schema is not None:
            payload["format"] = response_schema.model_json_schema()

        start = time.perf_counter()
        async with httpx.AsyncClient(
            timeout=self.timeout_seconds, transport=self._transport
        ) as client:
            try:
                resp = await client.post(f"{self.base_url}/api/chat", json=payload)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise LLMProviderError(f"Ollama request failed: {exc}") from exc
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        data = resp.json()
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise LLMProviderError(f"Malformed Ollama response: {data}") from exc

        return LLMResponse(
            content=content,
            model=data.get("model", self.model_name),
            provider=self.provider_name,
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            completion_tokens=int(data.get("eval_count", 0)),
            latency_ms=round(elapsed_ms, 3),
            raw=data,
        )


FakeResponder = Callable[[Sequence[LLMMessage], type[BaseModel] | None], str]


class FakeLLM(LLMProvider):
    """Deterministic stub LLM for unit tests, regression replay, and offline demos."""

    provider_name = "fake-stub"

    def __init__(
        self,
        responses: Sequence[str] | None = None,
        *,
        responder: FakeResponder | None = None,
        model_name: str = "fake-llm-v1",
        default_response: str = '{"status": "ok"}',
    ) -> None:
        self._queue: deque[str] = deque(responses or ())
        self._responder = responder
        self.model_name = model_name
        self._default_response = default_response
        self.calls: list[dict[str, Any]] = []

    def enqueue(self, *responses: str) -> None:
        """Append scripted responses to the FIFO response queue."""
        self._queue.extend(responses)

    async def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        response_schema: type[BaseModel] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        msg_list = list(messages)
        if self._queue:
            content = self._queue.popleft()
        elif self._responder is not None:
            content = self._responder(msg_list, response_schema)
        else:
            content = self._default_response

        prompt_tokens = sum(_estimate_tokens(m.content) for m in msg_list)
        completion_tokens = _estimate_tokens(content)
        self.calls.append(
            {
                "messages": [m.model_dump() for m in msg_list],
                "response_schema": response_schema.__name__ if response_schema else None,
                "temperature": temperature,
                "response": content,
            }
        )
        return LLMResponse(
            content=content,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=0.25,
            raw={"stub": True},
        )


def build_llm_from_env(settings: RuntimeSettings | None = None) -> LLMProvider:
    """Construct the configured LLMProvider from RuntimeSettings / environment."""
    cfg = settings or RuntimeSettings()
    provider = cfg.llm_provider.strip().lower()
    if provider == "openai":
        return OpenAICompatibleProvider(
            api_key=cfg.openai_api_key or "",
            base_url=cfg.openai_base_url,
            model=cfg.openai_model,
        )
    if provider == "ollama":
        return OllamaProvider(base_url=cfg.ollama_base_url, model=cfg.ollama_model)
    if provider == "fake":
        return FakeLLM()
    raise LLMProviderError(f"Unsupported LLM_PROVIDER: {cfg.llm_provider}")
