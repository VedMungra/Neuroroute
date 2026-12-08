"""API end to end, with fake providers and an SQLite trace store."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from neuroroute.api.app import create_app
from neuroroute.budget import MemoryTokenBucket
from neuroroute.cache import MemoryCache
from neuroroute.db.store import TraceStore
from neuroroute.wiring import Components
from tests.conftest import FakeRetriever, make_engine


@pytest.fixture
def client(cfg, gateway, tmp_path):
    pytest.importorskip("aiosqlite")
    store = TraceStore(f"sqlite+aiosqlite:///{tmp_path / 't.db'}")
    eng = make_engine(cfg, gateway)
    eng.store, eng.cache, eng.bucket = store, MemoryCache(), MemoryTokenBucket(3, 0.0001)
    comp = Components(cfg, eng, gateway, FakeRetriever(), store, None, "test", False)
    asyncio.run(store.init())
    with TestClient(create_app(comp)) as c:
        yield c
    asyncio.run(store.engine.dispose())


def test_answer_trace_metrics_roundtrip(client):
    r = client.post("/v1/answer", json={"query": "What is the capital of France?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "42" and body["route"] == "small"
    assert r.headers["x-request-id"]

    t = client.get(f"/v1/traces/{body['trace_id']}").json()
    assert t["steps"] and t["steps"][0]["kind"] == "route"
    assert client.get("/v1/traces").json()[0]["id"] == body["trace_id"]

    again = client.post("/v1/answer", json={"query": "what is the capital of france"}).json()
    assert again["cached"] is True

    m = client.get("/v1/metrics").json()
    assert m["requests"] == 2 and m["cache_hit_rate"] == 0.5
    assert m["cost_saved_pct"] > 0


def test_rate_limit_and_validation(client):
    assert client.post("/v1/answer", json={"query": "q", "mode": "bad"}).status_code == 400
    assert client.post("/v1/answer", json={}).status_code == 422
    codes = [client.post("/v1/answer", json={"query": f"q{i}"}).status_code for i in range(4)]
    assert 429 in codes


def test_audio_upload(client):
    r = client.post(
        "/v1/answer", files={"audio": ("q.webm", b"bytes", "audio/webm")}, data={"mode": "auto"}
    )
    assert r.status_code == 200, r.text
    assert r.json()["transcript"] == "what is the capital of france"


def test_health_and_config(client):
    h = client.get("/health")
    assert h.json()["checks"]["database"] is True
    assert "auto" in client.get("/v1/config").json()["modes"]
    assert client.get("/v1/traces/nope").status_code == 404


def test_failed_requests_are_errors_not_savings(client, providers):
    from neuroroute.providers.base import ProviderError

    for p in providers.values():
        p.fail_with = ProviderError("down", provider=p.name, retryable=False)
        p.fail_times = -1
    r = client.post("/v1/answer", json={"query": "anything"})
    assert r.status_code == 503
    m = client.get("/v1/metrics").json()
    assert m["requests"] == 1 and m["answered"] == 0 and m["errors"] == 1
    assert "cost_saved_pct" not in m


def test_control_characters_are_dropped_before_any_model_call(client):
    # PostgreSQL cannot store NUL: such a question used to be answered (and paid for), then
    # fail with a 500 when its trace was saved.
    r = client.post("/v1/answer", json={"query": "What is the capital\u0000 of France?\u0007"})
    assert r.status_code == 200, r.text
    assert r.json()["query"] == "What is the capital of France?"
    assert client.post("/v1/answer", json={"query": "\u0000\u0001 "}).status_code == 422
    form = client.post("/v1/answer", files={"query": (None, "\u0000"), "mode": (None, "auto")})
    assert form.status_code == 400, form.text  # multipart: nothing left to answer


def test_live_router_result_is_served_next_to_the_first_benchmark(client):
    """The router now live has its own held-out result (docs/live-router.json); the dashboard
    shows it before the first benchmark, which measured router v1."""
    b = client.get("/v1/benchmark").json()
    assert b["live_router"]["router"] == "v3" and b["live_router"]["all"]["n"] == 359
    assert b["headline"]  # the first benchmark is still there
    client.post("/v1/answer", json={"query": "What is the capital of France?"})
    assert client.get("/v1/metrics").json()["router_headline"].startswith("Router v3")


def test_transcribe_returns_the_text_and_answers_nothing(api):
    r = api.post("/v1/transcribe", files={"audio": ("q.webm", b"bytes", "audio/webm")})
    assert r.status_code == 200 and r.json() == {"text": "what is the capital of france"}
    assert api.get("/v1/traces").json() == []  # nothing was routed or answered
    assert api.post("/v1/transcribe", json={}).status_code == 415


def test_the_metrics_headline_includes_the_larger_test(api):
    headline = api.get("/v1/metrics").json()["router_headline"]
    assert "359 held-out questions" in headline and "1,000 more new questions" in headline
