"""API contract and input limits: the routes, status codes and error shapes a client relies on,
and the requests a public server must refuse before they reach a model."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from neuroroute.api.app import MAX_AUDIO_BYTES, create_app
from neuroroute.api.schemas import MAX_QUERY_CHARS
from neuroroute.budget import MemoryTokenBucket
from neuroroute.cache import MemoryCache
from neuroroute.db.store import TraceStore
from neuroroute.providers.base import ProviderError
from neuroroute.wiring import Components
from tests.conftest import FakeRetriever, make_engine


@pytest.fixture
def api(cfg, gateway, providers, tmp_path):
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


def model_calls(providers) -> int:
    return sum(len(p.calls) for p in providers.values())


def test_routes_and_methods_are_the_published_contract(api):
    spec = api.get("/openapi.json").json()
    routes = {(p, m) for p, ops in spec["paths"].items() for m in ops}
    assert routes == {
        ("/v1/answer", "post"),
        ("/v1/traces", "get"),
        ("/v1/traces/{trace_id}", "get"),
        ("/v1/metrics", "get"),
        ("/v1/benchmark", "get"),
        ("/v1/config", "get"),
        ("/health", "get"),
    }
    answer = spec["components"]["schemas"]["AnswerResponse"]["properties"]
    for field in ("trace_id", "answer", "route", "confidence", "cost_usd", "latency_ms", "steps"):
        assert field in answer


def test_answer_response_has_the_documented_fields(api):
    body = api.post("/v1/answer", json={"query": "What is the capital of France?"}).json()
    for field in ("trace_id", "answer", "route", "final_route", "confidence", "low_confidence"):
        assert field in body
    assert body["complexity"] in ("easy", "moderate", "high-risk")
    assert body["plan"] and body["plan"][0] == body["route"]
    assert body["cost_usd"] >= 0 and body["latency_ms"] >= 0
    assert all({"kind", "name", "cost_usd"} <= set(s) for s in body["steps"])


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"query": ""},
        {"query": "   \n\t "},
        {"query": "x" * (MAX_QUERY_CHARS + 1)},
        {"query": 42},
        {"query": "ok", "mode": "m" * 100},
    ],
)
def test_bad_json_bodies_are_422_and_never_reach_a_model(api, payload):
    r = api.post("/v1/answer", json=payload)
    assert r.status_code == 422, r.text
    assert "detail" in r.json()
    assert model_calls(api.providers) == 0


def test_malformed_json_is_422(api):
    r = api.post("/v1/answer", content=b"{not json", headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert model_calls(api.providers) == 0


def test_unknown_mode_is_400(api):
    r = api.post("/v1/answer", json={"query": "q", "mode": "gpt-99"})
    assert r.status_code == 400 and "mode must be one of" in r.json()["detail"]


def test_multipart_query_has_the_same_length_limit(api):
    # (None, value) sends a plain multipart field, as the dashboard's audio form does
    r = api.post("/v1/answer", files={"query": (None, "x" * (MAX_QUERY_CHARS + 1))})
    assert r.status_code == 422
    r = api.post("/v1/answer", files={"query": (None, "   ")})
    assert r.status_code == 400  # blank text and no audio: nothing to answer
    assert model_calls(api.providers) == 0


def test_oversized_audio_is_413(api):
    big = b"0" * (MAX_AUDIO_BYTES + 1)
    r = api.post("/v1/answer", files={"audio": ("big.webm", big, "audio/webm")})
    assert r.status_code == 413
    assert model_calls(api.providers) == 0


def test_query_is_stripped_before_answering(api):
    body = api.post("/v1/answer", json={"query": "  What is the capital of France?  "}).json()
    assert body["query"] == "What is the capital of France?"


def test_traces_limit_is_clamped_and_unknown_trace_is_404(api):
    for i in range(3):
        api.post("/v1/answer", json={"query": f"q{i}"})
    assert len(api.get("/v1/traces?limit=-5").json()) == 1
    assert len(api.get("/v1/traces?limit=100000").json()) == 3
    assert api.get("/v1/traces?limit=abc").status_code == 422
    assert api.get("/v1/traces/does-not-exist").status_code == 404


def test_wrong_method_and_unknown_path(api):
    assert api.get("/v1/answer").status_code == 405
    assert api.get("/v1/nope").status_code == 404


def test_cors_allows_only_configured_origins(api):
    pre = {"access-control-request-method": "POST"}
    ok = api.options("/v1/answer", headers={"origin": "http://localhost:5173", **pre})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = api.options("/v1/answer", headers={"origin": "https://evil.example", **pre})
    assert "access-control-allow-origin" not in bad.headers


def test_request_id_is_echoed_or_generated(api):
    r = api.get("/health", headers={"x-request-id": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"
    assert api.get("/health").headers["x-request-id"]


def test_health_reports_dependencies(api):
    body = api.get("/health").json()
    assert body["status"] == "ok"
    assert {"redis", "database", "qdrant", "router", "calibrated", "breakers"} <= set(
        body["checks"]
    )


def test_provider_outage_is_503_not_500(api, providers):
    for p in providers.values():  # retryable: retried, then the fallback, then 503
        p.fail_with = ProviderError("upstream 502", provider=p.name, retryable=True)
        p.fail_times = -1  # fail every call
    r = api.post("/v1/answer", json={"query": "anything?"})
    assert r.status_code == 503
    assert r.json()["detail"] == "every model provider is unavailable"


def test_trace_store_outage_does_not_fail_the_answer(api, monkeypatch):
    async def broken(row):
        raise ConnectionError("database down")

    monkeypatch.setattr(api.app.state.c.engine.store, "save", broken)
    r = api.post("/v1/answer", json={"query": "What is 2 + 2?"})
    assert r.status_code == 200


def transcribed_names(providers) -> list[str]:
    return [c["transcribe"] for c in providers["groq"].calls if "transcribe" in c]


@pytest.mark.parametrize(
    ("name", "ctype", "sent"),
    [
        ("question.webm", "audio/webm", "audio.webm"),
        ("Voice Memo 12.M4A", "audio/x-m4a", "audio.m4a"),
        ("blob", "audio/webm;codecs=opus", "audio.webm"),  # what browsers send
        ("recording.bin", "audio/ogg", "audio.ogg"),
    ],
)
def test_audio_format_comes_from_extension_or_content_type(api, name, ctype, sent):
    r = api.post("/v1/answer", files={"audio": (name, b"bytes", ctype)})
    assert r.status_code == 200, r.text
    assert transcribed_names(api.providers) == [sent]  # never the client's own file name


def test_unsupported_audio_is_415_before_transcription(api):
    r = api.post("/v1/answer", files={"audio": ("notes.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 415 and "webm" in r.json()["detail"]
    assert model_calls(api.providers) == 0


@pytest.mark.parametrize(("status", "code"), [(400, 422), (413, 422), (429, 503), (500, 503)])
def test_transcription_errors_are_plain_and_correctly_classed(api, status, code):
    groq = api.providers["groq"]
    groq.fail_with = ProviderError(
        "groq: Error code: 400 - {'error': {'message': 'internal detail'}}",
        provider="groq",
        retryable=False,
        status=status,
    )
    groq.fail_times = 1
    r = api.post("/v1/answer", files={"audio": ("q.webm", b"bytes", "audio/webm")})
    assert r.status_code == code
    detail = r.json()["detail"]
    assert "groq" not in detail and "internal detail" not in detail
