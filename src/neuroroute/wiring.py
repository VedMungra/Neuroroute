"""Builds an Engine from settings and config. Shared by the API and the eval harness."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from redis.asyncio import BlockingConnectionPool, Redis

from neuroroute.budget import (
    DailySpend,
    MemoryDailySpend,
    MemoryTokenBucket,
    RedisDailySpend,
    RedisTokenBucket,
    TokenBucket,
)
from neuroroute.cache import LAST_GOOD_PREFIX, MemoryCache, NoCache, RedisCache, ResponseCache
from neuroroute.confidence import Calibrator, ConfidenceScorer
from neuroroute.config import AppConfig, load_config
from neuroroute.db.store import NullStore, Store, TraceStore
from neuroroute.engine import Engine
from neuroroute.logs import log
from neuroroute.providers.anthropic_provider import AnthropicProvider
from neuroroute.providers.breaker import Breaker, MemoryBreaker, RedisBreaker
from neuroroute.providers.gateway import Gateway
from neuroroute.providers.groq_provider import GroqProvider
from neuroroute.providers.openrouter_provider import OpenRouterProvider
from neuroroute.providers.replay import ReplayCache
from neuroroute.resilient import RedisOutage, Resilient
from neuroroute.router.features import FeatureBuilder
from neuroroute.router.model import HeuristicRouter, LearnedRouter, Router, RouterBundle
from neuroroute.router.similar import SimilarQuestions
from neuroroute.routes import Executor
from neuroroute.semantic_cache import SemanticIndex
from neuroroute.settings import Settings
from neuroroute.tools.retrieval import Embedder, Retriever
from neuroroute.tools.web import WebSearch


@dataclass
class Components:
    cfg: AppConfig
    engine: Engine
    gateway: Gateway
    retriever: Retriever | None
    store: Store
    redis: Redis | None
    router_kind: str
    calibrated: bool


REDIS_MAX_CONNECTIONS = 100


async def connect_redis(url: str | None) -> Redis | None:
    if not url:
        return None
    # Blocking pool: a burst waits up to 5 s for a free connection. The default pool raises
    # MaxConnectionsError past 100 connections, which would fail requests under load.
    # Short socket timeouts: if Redis stops mid-run, a call fails in about a second and the
    # in-memory fallback answers (resilient.py) instead of the request hanging.
    pool = BlockingConnectionPool.from_url(
        url,
        max_connections=REDIS_MAX_CONNECTIONS,
        timeout=5,
        decode_responses=True,
        socket_connect_timeout=1,
        socket_timeout=1,
    )
    r = Redis.from_pool(pool)  # closing the client also closes its pool
    try:
        await r.ping()
        return r
    except Exception as e:
        log.warning("redis_unavailable_using_memory", error=str(e))
        await r.aclose()
        return None


def load_router(
    cfg: AppConfig, embedder: Embedder | None, path: str | Path | None = None
) -> tuple[Router, str]:
    p = Path(path or cfg.routing.router.path)
    if p.exists():
        bundle = RouterBundle.load(p)
        feats = FeatureBuilder(embedder if bundle.uses_embedding else None)
        return LearnedRouter(bundle, feats), bundle.kind
    log.warning("router_not_trained_using_heuristic", path=str(p))
    return HeuristicRouter(cfg.route_names), "heuristic"


async def build(
    settings: Settings,
    *,
    for_eval: bool = False,
    replay: ReplayCache | None = None,
    router: Router | None = None,
    tau: float | None = None,
    escalate: bool = True,
    web: WebSearch | None = None,
    today: date | None = None,
    fallback: bool = True,
) -> Components:
    cfg = load_config(settings.config_dir)
    groq = GroqProvider(settings.groq_api_key.get_secret_value())
    anth = AnthropicProvider(settings.anthropic_api_key.get_secret_value())
    openrouter = OpenRouterProvider(settings.openrouter_api_key.get_secret_value())
    providers = {"groq": groq, "anthropic": anth, "openrouter": openrouter}

    redis = None if for_eval else await connect_redis(settings.redis_url)
    # One outage state for every part on this Redis: the first to find it down switches all
    # of them to memory, so a request waits for one timeout, not one per part.
    outage = RedisOutage()

    def resilient(primary, fallback, name: str) -> Resilient:
        return Resilient(primary, fallback, name, outage=outage)

    bc = cfg.budgets.circuit_breaker

    def new_breaker(name: str) -> Breaker:
        mem = MemoryBreaker(bc.failure_threshold, bc.reset_after_s)
        if redis is None:
            return mem
        shared = RedisBreaker(redis, name, bc.failure_threshold, bc.reset_after_s)
        return resilient(shared, mem, f"breaker:{name}")

    gateway = Gateway(
        cfg,
        providers,
        breaker_factory=new_breaker,
        replay=replay,
        blocked_tiers=set(settings.chaos_block_tiers),
        allow_fallback=fallback,
    )

    embedder = Embedder(cfg.routing.retrieval.embed_model)
    retriever = Retriever(settings.qdrant_url, cfg.routing.retrieval.collection, embedder)
    web = web or WebSearch(
        settings.tavily_api_key.get_secret_value(), contact=settings.web_search_contact
    )
    pinned = today or settings.answer_date
    executor = Executor(
        cfg,
        gateway,
        retriever,
        web,
        (lambda: pinned) if pinned else date.today,
        # The benchmark protocol counts model tokens only; fees are reported separately.
        search_fee_usd=0.0 if for_eval else None,
    )

    calibrator = Calibrator.load(cfg.routing.confidence.calibrator_path)
    scorer = ConfidenceScorer(cfg.routing.confidence, gateway, calibrator)
    if router is None:
        router, router_kind = load_router(cfg, embedder)
    else:
        router_kind = "custom"

    store: Store
    cache: ResponseCache
    bucket: TokenBucket | None
    daily: DailySpend | None = None
    searches: DailySpend | None = None
    last_good: ResponseCache | None = None
    if for_eval:
        store, cache, bucket = NullStore(), NoCache(), None
        client_bucket = None
    else:
        if (
            settings.daily_budget_usd is not None
            or settings.daily_budget_per_client_usd is not None
        ):
            daily = (
                resilient(RedisDailySpend(redis), MemoryDailySpend(), "daily_spend")
                if redis
                else MemoryDailySpend()
            )
        wc = cfg.routing.web
        if wc.daily_search_limit is not None or wc.daily_search_limit_per_client is not None:
            searches = (
                resilient(
                    RedisDailySpend(redis, prefix="searches"), MemoryDailySpend(), "daily_searches"
                )
                if redis
                else MemoryDailySpend()
            )
        ts = TraceStore(settings.database_url)
        await ts.init()
        store = ts
        ttl = cfg.routing.cache.ttl_s
        cache = (
            resilient(RedisCache(redis, ttl), MemoryCache(ttl), "cache")
            if redis
            else MemoryCache(ttl)
        )
        keep = cfg.routing.cache.last_good_ttl_s
        last_good = (
            resilient(
                RedisCache(redis, keep, prefix=LAST_GOOD_PREFIX),
                MemoryCache(keep, prefix=LAST_GOOD_PREFIX),
                "last_good",
            )
            if redis
            else MemoryCache(keep, prefix=LAST_GOOD_PREFIX)
        )
        tb = cfg.budgets.token_bucket
        local_bucket = MemoryTokenBucket(tb.capacity, tb.refill_per_s)
        bucket = (
            resilient(
                RedisTokenBucket(redis, tb.capacity, tb.refill_per_s), local_bucket, "rate_limit"
            )
            if redis
            else local_bucket
        )
        pc = cfg.budgets.token_bucket_per_client
        local_client = MemoryTokenBucket(pc.capacity, pc.refill_per_s)
        client_bucket = (
            resilient(
                RedisTokenBucket(redis, pc.capacity, pc.refill_per_s),
                local_client,
                "rate_limit_client",
            )
            if redis
            else local_client
        )

    engine = Engine(
        cfg,
        executor,
        scorer,
        router,
        cache=cache,
        bucket=bucket,
        store=store,
        audio=groq,
        tau=tau,
        escalate=escalate,
        daily=daily,
        daily_max_usd=settings.daily_budget_usd,
        client_bucket=client_bucket,
        daily_per_client_usd=settings.daily_budget_per_client_usd,
        searches=searches,
        last_good=last_good,
        semantic=(
            SemanticIndex(embedder.embed, cfg.routing.cache.semantic_threshold)
            if not for_eval and cfg.routing.cache.semantic_threshold is not None
            else None
        ),
        similar=(
            SimilarQuestions.load(cfg.routing.router.similar_path, embedder.embed)
            if not for_eval and cfg.routing.router.similar_path
            else None
        ),
    )
    return Components(cfg, engine, gateway, retriever, store, redis, router_kind, calibrator.fitted)
