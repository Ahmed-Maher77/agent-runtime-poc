"""Embedding interfaces and local/remote implementations."""

from agent_runtime.embeddings.base import Embedder, cosine_similarity
from agent_runtime.embeddings.local import HashingEmbedder, TfidfSvdEmbedder
from agent_runtime.embeddings.remote import OpenAIEmbedder, build_embedder_from_env

__all__ = [
    "Embedder",
    "HashingEmbedder",
    "OpenAIEmbedder",
    "TfidfSvdEmbedder",
    "build_embedder_from_env",
    "cosine_similarity",
]
