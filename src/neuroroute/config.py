"""Typed loading of config/models.yaml, routing.yaml and budgets.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

Tier = Literal["small", "large", "top", "verifier"]
Tool = Literal["none", "math", "rag", "web"]


class ModelConfig(BaseModel):
    provider: Literal["groq", "anthropic", "openrouter"]
    id: str
    price_in: float  # USD per 1M input tokens
    price_out: float  # USD per 1M output tokens
    timeout_s: float = 30
    max_tokens: int = 1024
    effort: str | None = None  # reasoning effort (Anthropic / OpenRouter)
    extra: dict[str, Any] = Field(default_factory=dict)  # provider-specific kwargs

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.price_in + tokens_out * self.price_out) / 1_000_000


class AudioConfig(BaseModel):
    provider: Literal["groq"] = "groq"
    id: str = "whisper-large-v3-turbo"
    price_per_hour: float = 0.04


# The profile every request gets unless it asks for another: the tiers as written in models.yaml.
DEFAULT_PROFILE = "fast"


class ModelsFile(BaseModel):
    models: dict[str, ModelConfig]
    audio: AudioConfig = AudioConfig()
    # Tier -> the tiers that serve it, in order, when its endpoint fails (a single name is
    # a one-item chain). An entry served by an endpoint already tried is skipped.
    fallbacks: dict[str, list[str]] = Field(default_factory=dict)
    # Serving profiles: per request, a tier can be swapped for another (economy: small ->
    # small_economy, the same model on a cheaper, slower provider). Routing, tools and
    # fallbacks are unchanged; only the endpoint that serves the tier differs.
    profiles: dict[str, dict[str, str]] = Field(default_factory=dict)

    @field_validator("fallbacks", mode="before")
    @classmethod
    def _chains(cls, v):
        return {k: [d] if isinstance(d, str) else d for k, d in (v or {}).items()}

    @model_validator(mode="after")
    def _check(self) -> ModelsFile:
        for tier in ("small", "large", "top", "verifier"):
            if tier not in self.models:
                raise ValueError(f"models.yaml is missing tier '{tier}'")
        for src, chain in self.fallbacks.items():
            for dst in chain:
                if src not in self.models or dst not in self.models:
                    raise ValueError(f"fallback {src}->{dst} names an unknown tier")
        if DEFAULT_PROFILE in self.profiles:
            raise ValueError(f"profile '{DEFAULT_PROFILE}' is the tiers as written; do not map it")
        for name, swaps in self.profiles.items():
            for src, dst in swaps.items():
                if src not in self.models or dst not in self.models:
                    raise ValueError(f"profile {name}: {src}->{dst} names an unknown tier")
        return self

    @property
    def profile_names(self) -> list[str]:
        return [DEFAULT_PROFILE, *self.profiles]


class RouteSpec(BaseModel):
    tier: Tier
    tool: Tool
    # Measured mean model cost of one answer on this route (oracle run). With it, the policy
    # orders routes by expected cost, web search fee included; without it, by config order.
    usd: float | None = None


class RouterConfig(BaseModel):
    path: str = "models/router_v1.joblib"
    tau: float = 0.7
    # When no route reaches tau: among routes within `tie` of the best predicted success, the
    # cheapest. 0 = always the best.
    tie: float = 0.0
    # The accuracy dial: named bars a request may choose instead of tau
    # (experiments/accuracy_dial). `default_level` always means tau itself.
    levels: dict[str, float] = Field(default_factory=dict)
    default_level: str = "balanced"
    # "Why this route": the router's practice questions with their per-route results
    # (scripts/build_similar.py). None or a missing file: answers carry no similar questions.
    similar_path: str | None = None


class ConfidenceConfig(BaseModel):
    calibrator_path: str = "models/calibrator_v1.joblib"
    accept: float = 0.75
    # When the router's predicted success for its chosen route is at least this, take one
    # answer and return it: no extra samples, verifier or escalation. None = always check.
    skip_above: float | None = None
    samples: dict[str, int] = Field(default_factory=lambda: {"small": 3, "large": 1, "top": 1})
    sample_temperature: float = 0.7
    borderline: tuple[float, float] = (0.35, 0.85)
    weights: dict[str, float] = Field(
        default_factory=lambda: {"agreement": 0.5, "verifier": 0.35, "router": 0.15}
    )


class EscalationConfig(BaseModel):
    max_rungs: int = 2
    rung1_tier: Tier = "large"
    rung2_tier: Tier = "top"
    rung2_tools: list[Tool] = Field(default_factory=lambda: ["rag", "web"])


class RetrievalConfig(BaseModel):
    collection: str = "squad_passages"
    top_k: int = 4
    embed_model: str = "BAAI/bge-small-en-v1.5"


class WebConfig(BaseModel):
    max_results: int = 4
    # Time-sensitive questions search news from this window first ("day", "week", "month",
    # "year"); None searches the open web only.
    recent_window: Literal["day", "week", "month", "year"] | None = "year"
    # Fee per search request, added to the trace's cost (0 tracks model tokens only).
    usd_per_search: float = 0.0
    # Text kept from each result (whole words); None keeps all of it.
    max_chars_per_result: int | None = None
    # Search requests allowed per UTC day, for all visitors and for each one. Once used up,
    # the web route is not chosen and escalations answer without search. None = no limit.
    daily_search_limit: int | None = None
    daily_search_limit_per_client: int | None = None


class RiskConfig(BaseModel):
    # Requests for personal medical, legal, financial or security advice (risk.py): the large
    # model from the start, the full check every time, and this confidence bar.
    enabled: bool = True
    accept: float = 0.90


class CacheConfig(BaseModel):
    ttl_s: int = 86400
    # Answers built on web search results change with the news: kept this long instead.
    web_ttl_s: int = 3600
    # The last confident answer per question, served only when every provider fails.
    last_good_ttl_s: int = 7 * 86400
    # A reworded repeat at least this similar (bge-small cosine) reuses the cached answer;
    # None: exact repeats only. Measured in experiments/semantic_cache.
    semantic_threshold: float | None = None


class RoutingFile(BaseModel):
    routes: dict[str, RouteSpec]
    fixed_route: str = "large_rag"
    router: RouterConfig = RouterConfig()
    confidence: ConfidenceConfig = ConfidenceConfig()
    escalation: EscalationConfig = EscalationConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    web: WebConfig = WebConfig()
    cache: CacheConfig = CacheConfig()
    risk: RiskConfig = RiskConfig()

    @model_validator(mode="after")
    def _check(self) -> RoutingFile:
        if self.fixed_route not in self.routes:
            raise ValueError(f"fixed_route '{self.fixed_route}' is not a route")
        return self


class PerRequestBudget(BaseModel):
    max_usd: float = 0.01
    max_ms: float = 20000


class TokenBucketConfig(BaseModel):
    capacity: int = 60
    refill_per_s: float = 2.0


class FixedEstimate(BaseModel):
    tokens_in: int = 830  # budgets.yaml: measured on the benchmark
    tokens_out: int = 155


class BreakerConfig(BaseModel):
    failure_threshold: int = 3
    reset_after_s: float = 30


class BudgetsFile(BaseModel):
    per_request: PerRequestBudget = PerRequestBudget()
    token_bucket: TokenBucketConfig = TokenBucketConfig()
    # Per visitor (client IP), on top of the shared bucket: one client cannot use it all.
    token_bucket_per_client: TokenBucketConfig = TokenBucketConfig(capacity=10, refill_per_s=0.2)
    fixed_pipeline_estimate: FixedEstimate = FixedEstimate()
    circuit_breaker: BreakerConfig = BreakerConfig()


class AppConfig(BaseModel):
    models: ModelsFile
    routing: RoutingFile
    budgets: BudgetsFile

    @property
    def route_names(self) -> list[str]:
        """Routes in cost order, cheapest first (the order in routing.yaml)."""
        return list(self.routing.routes)


def _read(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(config_dir: Path | str = "config") -> AppConfig:
    d = Path(config_dir)
    return AppConfig(
        models=ModelsFile(**_read(d / "models.yaml")),
        routing=RoutingFile(**_read(d / "routing.yaml")),
        budgets=BudgetsFile(**_read(d / "budgets.yaml")),
    )
