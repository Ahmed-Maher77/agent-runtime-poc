# ADR-0001: LLM Provider and Swappable Embedding Abstraction

## Status
Accepted

## Context
The runtime needs to work offline and deterministically in CI/tests without paid API keys, while remaining drop-in compatible with OpenAI-compatible HTTP endpoints and local Ollama instances. Similarly, vector retrieval needs zero-dependency local embedders with a clean swap path to remote embedding APIs.

## Decision
1. Define `LLMProvider` (`src/agent_runtime/llm/base.py`) with async `generate(messages, response_schema, temperature) -> LLMResponse`.
2. Implement `OpenAICompatibleProvider` (`/chat/completions`), `OllamaProvider` (`/api/chat`), and `FakeLLM` (FIFO queue + callable responder).
3. Define `Embedder` (`src/agent_runtime/embeddings/base.py`) with `HashingEmbedder` (stateless streaming inserts), `TfidfSvdEmbedder` (higher semantic recall when fitted on a corpus), and `OpenAIEmbedder` (`/embeddings`).

## Consequences
- Every module can be unit-tested deterministically with `FakeLLM` and `httpx.MockTransport`.
- Switching to a real LLM or remote embedder only requires environment configuration (`LLM_PROVIDER`, `EMBEDDER_PROVIDER`).
