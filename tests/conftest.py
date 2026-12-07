"""Fakes: providers answer from a script, so tests cost nothing and run offline."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from neuroroute.confidence import Calibrator, ConfidenceScorer
from neuroroute.config import AppConfig, ModelConfig, load_config
from neuroroute.engine import Engine
from neuroroute.providers.base import Completion, ProviderError
from neuroroute.providers.gateway import Gateway
from neuroroute.routes import Executor

ROOT = Path(__file__).resolve().parents[1]

Script = Callable[[ModelConfig, list[dict], str | None, float | None], str]


class FakeProvider:
    def __init__(self, name: str, script: Script | None = None):
        self.name = name
        self.script = script or (lambda m, msgs, sys, t: "Answer: 42")
        self.calls: list[dict] = []
        self.fail_with: ProviderError | None = None
        self.fail_times = 0

    async def complete(self, model, messages, *, system=None, temperature=None, max_tokens=None):
        self.calls.append(
            {"model": model.id, "messages": messages, "system": system, "temperature": temperature}
        )
        if self.fail_with is not None and (self.fail_times != 0):
            self.fail_times -= 1
            raise self.fail_with
        text = self.script(model, messages, system, temperature)
        return Completion(text, model.id, self.name, 100, 20, model.cost(100, 20), 50.0)

    async def transcribe(self, audio, filename, cfg):
        self.calls.append({"transcribe": filename})
        if self.fail_with is not None and (self.fail_times != 0):
            self.fail_times -= 1
            raise self.fail_with
        return "what is the capital of france", 0.0001


class FakeRetriever:
    async def search(self, query, k=4):
        from neuroroute.tools.retrieval import Passage

        return [Passage(1, "Paris is the capital of France.", "France", 0.9)]

    async def healthy(self):
        return True


class FakeWeb:
    """A billed search; with free_fallback, paid=False answers from a free source instead."""

    def __init__(self, free_fallback: bool = False):
        self.calls: list[dict] = []
        self.free_fallback = free_fallback

    async def search(self, query, max_results=4, recent_window=None, on_call=None, paid=True):
        from neuroroute.tools.web import WebResult

        self.calls.append({"query": query, "recent_window": recent_window, "paid": paid})
        if not paid:
            return [WebResult("Article", "https://wiki.example", "A fact.", None, "wikipedia")]
        if on_call is not None:
            on_call()  # one billed search
        return [WebResult("News", "https://example.com", "Today's fact.", "2026-11-29")]


class FixedRouter:
    def __init__(self, probs: dict[str, float]):
        self.probs = probs

    async def predict(self, query, is_audio=False):
        return dict(self.probs)


@pytest.fixture
def cfg() -> AppConfig:
    """The real config, with small and large on Groq direct. Tests cover the two-provider
    setup (Groq + OpenRouter) whichever way config/models.yaml currently routes them."""
    c = load_config(ROOT / "config")
    # Engine tests exercise the full check path; skip_above has its own tests.
    c.routing.confidence.skip_above = None
    for tier, effort in (("small", "low"), ("large", "medium")):
        c.models.models[tier] = c.models.models[tier].model_copy(
            update={
                "provider": "groq",
                "price_in": 0.075 if tier == "small" else 0.15,
                "price_out": 0.30 if tier == "small" else 0.60,
                "effort": None,
                "extra": {"reasoning_effort": effort},
            }
        )
    return c


@pytest.fixture
def providers():
    return {
        "groq": FakeProvider("groq"),
        "openrouter": FakeProvider("openrouter"),
        "anthropic": FakeProvider("anthropic"),
    }


@pytest.fixture
def gateway(cfg, providers):
    return Gateway(cfg, providers, attempts=2, backoff_initial=0.0)


def make_engine(cfg, gateway, probs=None, **kw) -> Engine:
    ex = Executor(cfg, gateway, FakeRetriever(), FakeWeb())
    scorer = ConfidenceScorer(cfg.routing.confidence, gateway, Calibrator(None))
    probs = probs or dict.fromkeys(cfg.route_names, 0.9)
    return Engine(cfg, ex, scorer, FixedRouter(probs), audio=gateway.providers["groq"], **kw)


@pytest.fixture
def api(cfg, gateway, providers, tmp_path):
    """The real FastAPI app over fake providers, an in-memory cache and a SQLite trace store."""
    import asyncio

    from fastapi.testclient import TestClient

    from neuroroute.api.app import create_app
    from neuroroute.budget import MemoryTokenBucket
    from neuroroute.cache import MemoryCache
    from neuroroute.db.store import TraceStore
    from neuroroute.wiring import Components

    pytest.importorskip("aiosqlite")
    store = TraceStore(f"sqlite+aiosqlite:///{tmp_path / 't.db'}")
    eng = make_engine(cfg, gateway)
    eng.store, eng.cache, eng.bucket = store, MemoryCache(), MemoryTokenBucket(1000, 100)
    comp = Components(cfg, eng, gateway, FakeRetriever(), store, None, "test", True)
    asyncio.run(store.init())
    with TestClient(create_app(comp)) as c:
        c.providers = providers
        yield c
    asyncio.run(store.engine.dispose())
