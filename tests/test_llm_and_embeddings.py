"""Tests for LLM providers (OpenAI-compatible, Ollama, FakeLLM) and embedders."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from agent_runtime.config import RuntimeSettings
from agent_runtime.embeddings import (
    HashingEmbedder,
    OpenAIEmbedder,
    TfidfSvdEmbedder,
    build_embedder_from_env,
    cosine_similarity,
)
from agent_runtime.llm import (
    FakeLLM,
    LLMMessage,
    LLMProviderError,
    OllamaProvider,
    OpenAICompatibleProvider,
    build_llm_from_env,
)


class _SampleSchema(BaseModel):
    answer: str


async def test_openai_compatible_provider_parses_response_and_schema() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["auth"] = request.headers.get("Authorization")
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": '{"answer": "ok"}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 4},
            },
        )

    provider = OpenAICompatibleProvider(
        api_key="test-key",
        base_url="https://api.example.test/v1",
        model="gpt-4o-mini",
        transport=httpx.MockTransport(handler),
    )
    resp = await provider.generate(
        [LLMMessage(role="user", content="ping")],
        response_schema=_SampleSchema,
    )
    assert resp.content == '{"answer": "ok"}'
    assert resp.prompt_tokens == 12
    assert resp.completion_tokens == 4
    assert captured["auth"] == "Bearer test-key"
    assert captured["url"] == "https://api.example.test/v1/chat/completions"
    body = captured["body"]
    assert isinstance(body, dict)
    assert "response_format" in body


async def test_ollama_provider_parses_response_and_handles_http_error() -> None:
    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["stream"] is False
        assert "format" in body
        return httpx.Response(
            200,
            json={
                "model": "llama3.2",
                "message": {"content": '{"answer": "local"}'},
                "prompt_eval_count": 9,
                "eval_count": 5,
            },
        )

    provider = OllamaProvider(
        base_url="http://127.0.0.1:11434",
        model="llama3.2",
        transport=httpx.MockTransport(ok_handler),
    )
    resp = await provider.generate(
        [LLMMessage(role="user", content="hello")],
        response_schema=_SampleSchema,
    )
    assert resp.provider == "ollama"
    assert resp.content == '{"answer": "local"}'
    assert resp.prompt_tokens == 9

    def err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": "model loading"})

    failing = OllamaProvider(transport=httpx.MockTransport(err_handler))
    with pytest.raises(LLMProviderError):
        await failing.generate([LLMMessage(role="user", content="hello")])


async def test_fake_llm_and_env_factory() -> None:
    llm = FakeLLM(['{"answer": "one"}'])
    first = await llm.generate([LLMMessage(role="user", content="q1")])
    second = await llm.generate([LLMMessage(role="user", content="q2")])
    assert first.content == '{"answer": "one"}'
    assert second.content == '{"status": "ok"}'
    assert len(llm.calls) == 2

    cfg = RuntimeSettings(llm_provider="fake")
    built = build_llm_from_env(cfg)
    assert isinstance(built, FakeLLM)


def test_local_embedders_similarity_and_openai_embedder() -> None:
    hashing = HashingEmbedder(dim=128)
    vecs = hashing.embed(
        [
            "Redis connection pool exhausted during checkout",
            "Checkout failed because Redis connection pool ran out",
            "Quarterly payroll tax filing schedule for Europe",
        ]
    )
    assert len(vecs) == 3
    assert len(vecs[0]) == 128
    assert cosine_similarity(vecs[0], vecs[1]) > cosine_similarity(vecs[0], vecs[2])

    corpus = [
        "Kubernetes pod crashloop backoff due to OOMKill memory limit",
        "PostgreSQL primary database failover and replica lag alert",
        "Redis short term memory TTL expiration policy for sessions",
        "TLS certificate renewal failed on ingress gateway",
        "High CPU saturation in payment processing microservice",
    ]
    svd = TfidfSvdEmbedder(dim=16).fit(corpus)
    q = svd.embed_query("Redis session TTL expiry")
    docs = svd.embed(corpus)
    scores = [cosine_similarity(q, d) for d in docs]
    assert scores[2] == max(scores)

    def embed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": idx, "embedding": [0.1 * (idx + 1), 0.2, 0.3]}
                    for idx, _ in enumerate(body["input"])
                ]
            },
        )

    remote = OpenAIEmbedder(
        api_key="sk-test",
        base_url="https://api.example.test/v1",
        transport=httpx.MockTransport(embed_handler),
    )
    remote_vecs = remote.embed(["alpha", "beta"])
    assert remote.dimension == 3
    assert len(remote_vecs) == 2
    built_emb = build_embedder_from_env(RuntimeSettings(embedder_provider="hashing"))
    assert isinstance(built_emb, HashingEmbedder)
