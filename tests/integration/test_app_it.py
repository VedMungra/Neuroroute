"""The whole API as it runs in Docker: real wiring (`build`), Redis, Postgres and Qdrant, with
only the model providers faked. Covers what unit tests cannot: start-up, shared cache and
limits through Redis, traces through Postgres, and degraded modes when a service is down."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from neuroroute.api.app import create_app
from neuroroute.settings import Settings
from neuroroute.wiring import build
from tests.conftest import FakeProvider, FakeWeb, FixedRouter
from tests.integration.conftest import REDIS_URL


async def _build(settings: Settings):
    comp = await build(settings, router=FixedRouter(dict.fromkeys(ROUTES, 0.9)), web=FakeWeb())
    fakes = {name: FakeProvider(name) for name in comp.gateway.providers}
    comp.gateway.providers.update(fakes)
    comp.engine.audio = fakes["groq"]
    return comp, fakes


@contextmanager
def running_app(settings: Settings):
    """Build the components inside the test client's own event loop, as the real lifespan
    does: connections made in one loop cannot be used from another."""
    placeholder = SimpleNamespace(redis=None, router_kind="-", calibrated=False, retriever=None)
    app = create_app(placeholder)
    with TestClient(app) as client:
        comp, fakes = client.portal.call(_build, settings)
        app.state.c = comp
        try:
            yield client, comp, fakes
        finally:
            client.portal.call(comp.store.engine.dispose)


ROUTES = ["small", "small_math", "small_rag", "small_web", "large", "large_rag"]


@pytest.fixture
def settings(redis, clean_db, qdrant_url):
    return Settings(
        redis_url=REDIS_URL,
        database_url=clean_db,
        qdrant_url=qdrant_url,
        groq_api_key="",
        openrouter_api_key="",
        tavily_api_key="",
    )


def test_full_stack_answer_trace_cache_and_health(settings):
    with running_app(settings) as (client, comp, fakes):
        r = client.post("/v1/answer", json={"query": "What is the capital of France?"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["route"] == "small" and body["cost_usd"] > 0

        trace = client.get(f"/v1/traces/{body['trace_id']}").json()  # read back from Postgres
        assert trace["steps"] and trace["answer"] == body["answer"]

        again = client.post("/v1/answer", json={"query": "what is the capital of france"})
        assert again.json()["cached"] is True  # served from Redis
        calls = sum(len(f.calls) for f in fakes.values())
        client.post("/v1/answer", json={"query": "WHAT IS THE CAPITAL OF FRANCE?"})
        assert sum(len(f.calls) for f in fakes.values()) == calls

        h = client.get("/health").json()
        assert h["status"] == "ok"
        assert h["checks"]["redis"] and h["checks"]["database"] and h["checks"]["qdrant"]
        models = {comp.gateway.breaker_key(m) for m in comp.cfg.models.models.values()}
        assert set(h["checks"]["breakers"]) == models  # one breaker per served endpoint


def test_daily_cap_through_redis(settings):
    settings.daily_budget_usd = 1e-9
    with running_app(settings) as (client, _, _):
        assert client.post("/v1/answer", json={"query": "Who wrote Hamlet?"}).status_code == 200
        r = client.post("/v1/answer", json={"query": "Who painted the Mona Lisa?"})
        assert r.status_code == 429 and "daily budget" in r.json()["detail"]
        cached = client.post("/v1/answer", json={"query": "who wrote hamlet?"})
        assert cached.status_code == 200 and cached.json()["cached"]


def test_retrieval_route_still_answers_when_the_index_is_missing(settings):
    """The test Qdrant has no squad_passages collection: the RAG route must answer without
    context and say so in the trace, not fail."""
    with running_app(settings) as (client, _, _):
        r = client.post(
            "/v1/answer", json={"query": "According to the passage?", "mode": "small_rag"}
        )
        assert r.status_code == 200, r.text
        retrieval = [s for s in r.json()["steps"] if s["name"] == "retrieval"]
        assert retrieval and retrieval[0]["detail"].get("error")


def test_redis_down_at_start_falls_back_to_memory(clean_db, qdrant_url):
    s = Settings(redis_url="redis://localhost:1/0", database_url=clean_db, qdrant_url=qdrant_url)
    with running_app(s) as (client, comp, _):
        assert comp.redis is None
        assert client.post("/v1/answer", json={"query": "What is 2 + 2?"}).status_code == 200
        assert client.get("/health").json()["checks"]["redis"] is False


def test_redis_stopping_mid_run_does_not_stop_answers(settings, redis):
    """CLIENT PAUSE makes the real Redis stop answering for 8 seconds, as a hung or
    restarting server would. Requests keep being answered from in-memory state, /health says
    degraded, and Redis is used again once it is back."""
    import time

    with running_app(settings) as (client, comp, _):
        assert client.post("/v1/answer", json={"query": "Who wrote Hamlet?"}).status_code == 200

        client.portal.call(comp.redis.execute_command, "CLIENT", "PAUSE", "8000", "ALL")
        t0 = time.perf_counter()
        r = client.post("/v1/answer", json={"query": "Who painted the Mona Lisa?"})
        assert r.status_code == 200, r.text
        assert r.json()["answer"]
        r2 = client.post("/v1/answer", json={"query": "Who painted the Mona Lisa?"})
        assert r2.status_code == 200 and r2.json()["cached"]  # memory cache while Redis is out
        assert time.perf_counter() - t0 < 6  # about 1 s per Redis-backed part, then memory
        h = client.get("/health")
        assert h.status_code == 200 and h.json()["status"] == "degraded"
        assert h.json()["checks"]["redis"] is False

        time.sleep(max(0.0, 8.5 - (time.perf_counter() - t0)))  # pause over
        assert client.get("/health").json()["checks"]["redis"] is True
        r3 = client.post("/v1/answer", json={"query": "What is the capital of Japan?"})
        assert r3.status_code == 200
