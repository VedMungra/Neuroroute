"""Smoke tests against a running deployment, through Caddy, the way a browser reaches it.

    SMOKE_URL=https://<dns-name> uv run pytest -m smoke tests/smoke

Free by default: nothing here calls a model. SMOKE_PAID=1 adds one real question (about
$0.0001, then cached). Against localhost, Caddy's local certificate is accepted.
"""

from __future__ import annotations

import os
import socket
import ssl
from urllib.parse import urlparse

import httpx
import pytest

URL = os.getenv("SMOKE_URL", "https://localhost").rstrip("/")
HOST = urlparse(URL).hostname or "localhost"
LOCAL = HOST in ("localhost", "127.0.0.1")

pytestmark = pytest.mark.smoke


@pytest.fixture(scope="module")
def http():
    try:
        with httpx.Client(base_url=URL, verify=not LOCAL, timeout=30) as c:
            c.get("/health")
            yield c
    except httpx.ConnectError as e:
        pytest.skip(f"{URL} is not reachable: {e}")


# Router v2: ExtraTrees trained on 1,000 practice questions (design decisions, section 12).
SHIPPED_ROUTER = "extratrees"


def test_health_is_ok_with_the_shipped_router(http):
    r = http.get("/health")
    assert r.status_code == 200, r.text
    checks = r.json()["checks"]
    assert checks["database"] and checks["redis"] and checks["qdrant"]
    assert checks["router"] == SHIPPED_ROUTER and checks["calibrated"] is True
    # half_open lets traffic through; open would mean a provider is being skipped
    assert "open" not in checks["breakers"].values(), checks["breakers"]


def test_config_matches_the_tested_design(http):
    cfg = http.get("/v1/config").json()
    assert cfg["tau"] == 0.8 and cfg["router"] == SHIPPED_ROUTER and cfg["calibrated"]
    assert {"auto", "fixed", "small", "large_rag"} <= set(cfg["modes"])


def test_benchmark_is_the_fresh_test_split(http):
    b = http.get("/v1/benchmark").json()
    assert b["split"] == "fresh" and b["n_test"] == 158
    assert b["strategies"]["neuroroute"]["accuracy"] > b["strategies"]["fixed"]["accuracy"]


def test_dashboard_is_served_with_security_headers(http):
    r = http.get("/")
    assert r.status_code == 200 and '<div id="root">' in r.text
    h = r.headers
    assert h["x-content-type-options"] == "nosniff"
    assert h["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in h["content-security-policy"]
    assert "microphone=(self)" in h["permissions-policy"]
    assert "server" not in h
    # the single-page app handles its own routes
    assert http.get("/some/client/route").status_code == 200


def test_static_assets_load(http):
    html = http.get("/").text
    assets = [p.split('"')[0] for p in html.split('src="')[1:]] + [
        p.split('"')[0] for p in html.split('href="')[1:] if p.startswith("/assets/")
    ]
    assert assets
    for a in assets:
        assert http.get(a).status_code == 200, a


def test_bad_requests_are_refused_without_calling_a_model(http):
    assert http.post("/v1/answer", json={"query": "   "}).status_code == 422
    assert http.post("/v1/answer", json={"query": "q", "mode": "nope"}).status_code == 400
    assert http.get("/v1/does-not-exist").status_code == 404


def test_caddy_refuses_bodies_over_16_mb():
    """Headers only, announcing 17 MB with Expect: 100-continue: Caddy must answer 413 before
    any of the body is sent, the way curl and browsers upload large files."""
    u = urlparse(URL)
    ctx = ssl.create_default_context()
    if LOCAL:
        ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE
    raw = socket.create_connection((HOST, u.port or 443), timeout=10)
    with ctx.wrap_socket(raw, server_hostname=HOST) as s:
        s.sendall(
            f"POST /v1/answer HTTP/1.1\r\nHost: {HOST}\r\n"
            "Content-Type: application/octet-stream\r\nContent-Length: 17000000\r\n"
            "Expect: 100-continue\r\n\r\n".encode()
        )
        status_line = s.recv(256).split(b"\r\n")[0]
    assert b" 413" in status_line, status_line


def test_unsupported_audio_is_refused_before_transcription(http):
    r = http.post("/v1/answer", files={"audio": ("notes.pdf", b"%PDF-1.4", "application/pdf")})
    assert r.status_code == 415


@pytest.mark.skipif(LOCAL, reason="on localhost the dev ports are published on purpose")
@pytest.mark.parametrize("port", [8000, 6379, 6380, 5432, 6333])
def test_internal_services_are_not_reachable_from_outside(port):
    with pytest.raises(OSError):
        socket.create_connection((HOST, port), timeout=3).close()


@pytest.mark.skipif(os.getenv("SMOKE_PAID") != "1", reason="set SMOKE_PAID=1 (one real call)")
def test_one_real_answer_then_a_free_cached_one(http):
    q = {"query": "What is the capital of France?"}
    first = http.post("/v1/answer", json=q)
    assert first.status_code == 200, first.text
    assert "paris" in first.json()["answer"].lower()
    again = http.post("/v1/answer", json=q).json()
    assert again["cached"] and again["cost_usd"] == 0
