"""Environment settings. Bad or missing config fails at startup, not mid-request."""

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Lists come from env as comma-separated text ("a,b") or JSON ('["a","b"]').
CsvList = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: SecretStr = SecretStr("")
    anthropic_api_key: SecretStr = SecretStr("")  # optional: direct Anthropic access
    # Optional: sent as X-Admin-Token, lets the operator see every visitor's traces.
    admin_token: SecretStr = SecretStr("")
    openrouter_api_key: SecretStr = SecretStr("")
    tavily_api_key: SecretStr = SecretStr("")
    # Contact (a URL or email) for the Wikipedia fallback's User-Agent. Wikimedia's policy
    # asks automated clients for one and refuses many without it. A fork should set its own.
    web_search_contact: str = "https://github.com/VedMungra/Neuroroute"

    database_url: str = "postgresql+asyncpg://neuroroute:neuroroute@localhost:5432/neuroroute"
    redis_url: str | None = "redis://localhost:6379/0"
    qdrant_url: str = "http://localhost:6333"

    config_dir: Path = Path("config")
    log_level: str = "INFO"
    cors_origins: CsvList = Field(default_factory=lambda: ["http://localhost:5173"])
    results_path: Path = Path("docs/results.json")
    # Chaos test: model tiers to treat as down, e.g. CHAOS_BLOCK_TIERS=large
    chaos_block_tiers: CsvList = Field(default_factory=list)
    # The date web prompts call "today" (YYYY-MM-DD). Unset: the real date. The eval pins it.
    answer_date: date | None = None
    # Spending cap per UTC day for a public deployment; unset means no cap.
    daily_budget_usd: float | None = None
    daily_budget_per_client_usd: float | None = None  # per visitor (client IP), per UTC day

    @field_validator("cors_origins", "chaos_block_tiers", mode="before")
    @classmethod
    def _split(cls, v):
        if isinstance(v, str):
            v = v.strip()
            if v.startswith("["):
                import json

                return json.loads(v)
            return [x.strip() for x in v.split(",") if x.strip()]
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
