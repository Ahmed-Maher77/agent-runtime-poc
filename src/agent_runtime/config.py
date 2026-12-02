"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from agent_runtime.mcp_server.security import Principal


class RuntimeSettings(BaseSettings):
    """Typed application settings for the agent runtime."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_provider: str = "fake"
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.2"

    embedder_provider: str = "hashing"
    redis_url: str | None = None

    # `key:caller:tenant[|tenant2...]` pairs, comma-separated. No default: with no keys
    # configured the HTTP MCP server refuses to start and the API rejects every /runs call.
    mcp_api_keys: str = ""
    mcp_rate_limit_requests: int = 30
    mcp_rate_limit_window_seconds: float = 60.0

    slack_webhook_url: str | None = None
    # Shared secret guarding /approvals/*. When unset those endpoints return 503 (fail closed).
    approval_webhook_secret: str | None = None
    # Test/demo only: lets POST /runs accept `confidence_override`. Never enable in production.
    enable_demo_confidence_override: bool = False

    otel_console_export: bool = False
    audit_log_dir: str = "runtime_logs"

    def parse_mcp_api_keys(self) -> dict[str, Principal]:
        """Parse `key:caller:tenant[|tenant2...]` entries into a key -> Principal lookup."""
        from agent_runtime.mcp_server.security import parse_api_keys  # avoid import cycle

        return parse_api_keys(self.mcp_api_keys)
