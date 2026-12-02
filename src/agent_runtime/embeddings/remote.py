"""Remote OpenAI-compatible embedding adapter."""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from agent_runtime.config import RuntimeSettings
from agent_runtime.embeddings.base import Embedder
from agent_runtime.embeddings.local import HashingEmbedder, TfidfSvdEmbedder


class OpenAIEmbedder(Embedder):
    """Calls an OpenAI-compatible `/embeddings` HTTP endpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.openai.com/v1",
        model: str = "text-embedding-3-small",
        dim: int = 1536,
        timeout_seconds: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required for OpenAIEmbedder")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimension = dim
        self.timeout_seconds = timeout_seconds
        self._transport = transport

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self.timeout_seconds, transport=self._transport) as client:
            resp = client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self.model, "input": list(texts)},
            )
            resp.raise_for_status()
        payload = resp.json()
        items = sorted(payload["data"], key=lambda item: item["index"])
        vectors = [[float(v) for v in item["embedding"]] for item in items]
        if vectors:
            self.dimension = len(vectors[0])
        return vectors


def build_embedder_from_env(settings: RuntimeSettings | None = None) -> Embedder:
    """Construct an Embedder instance from RuntimeSettings."""
    cfg = settings or RuntimeSettings()
    provider = cfg.embedder_provider.strip().lower()
    if provider == "hashing":
        return HashingEmbedder()
    if provider == "tfidf_svd":
        return TfidfSvdEmbedder()
    if provider == "openai":
        return OpenAIEmbedder(
            api_key=cfg.openai_api_key or "",
            base_url=cfg.openai_base_url,
        )
    raise ValueError(f"Unsupported EMBEDDER_PROVIDER: {cfg.embedder_provider}")
