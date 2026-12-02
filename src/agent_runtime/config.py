"""Runtime configuration loaded from environment variables."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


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

    mcp_api_keys: str = "dev-key-1:demo-agent,ops-key-1:ops-client"
    mcp_rate_limit_requests: int = 30
    mcp_rate_limit_window_seconds: float = 60.0

    slack_webhook_url: str | None = None
    approval_webhook_secret: str | None = None

    otel_console_export: bool = False
    audit_log_dir: str = "runtime_logs"

    def parse_mcp_api_keys(self) -> dict[str, str]:
        """Parse comma-separated `key:caller_id` pairs into a lookup dict."""
        mapping: dict[str, str] = {}
        for raw_entry in self.mcp_api_keys.split(","):
            entry = raw_entry.strip()
            if not entry or ":" not in entry:
                continue
            token, caller_id = entry.split(":", 1)
            if token.strip() and caller_id.strip():
                mapping[token.strip()] = caller_id.strip()
        return mapping
