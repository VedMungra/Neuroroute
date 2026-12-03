"""Integration fixtures: real Redis, Postgres and Qdrant (tests/integration/compose.yml, or CI
service containers), fake model providers, so nothing here costs money.

Run with `pytest -m integration`. A service that is not reachable skips its tests, unless
IT_REQUIRED=1 (set in CI), which turns the skip into a failure."""

from __future__ import annotations

import os
import socket
import uuid
from urllib.parse import urlparse

import pytest

REDIS_URL = os.getenv("IT_REDIS_URL", "redis://localhost:16379/0")
DATABASE_URL = os.getenv(
    "IT_DATABASE_URL", "postgresql+asyncpg://neuroroute:neuroroute@localhost:15432/neuroroute_it"
)
QDRANT_URL = os.getenv("IT_QDRANT_URL", "http://localhost:16333")


def pytest_collection_modifyitems(items):
    for item in items:
        if "tests/integration" in item.nodeid.replace("\\", "/"):
            item.add_marker(pytest.mark.integration)


def _require(url: str, default_port: int) -> None:
    u = urlparse(url.replace("+asyncpg", ""))
    try:
        socket.create_connection((u.hostname or "localhost", u.port or default_port), 2).close()
    except OSError:
        msg = f"{url} is not reachable; start tests/integration/compose.yml"
        if os.getenv("IT_REQUIRED") == "1":
            pytest.fail(msg)
        pytest.skip(msg)


@pytest.fixture
async def redis():
    _require(REDIS_URL, 6379)
    from neuroroute.wiring import connect_redis

    r = await connect_redis(REDIS_URL)  # the API's own client and pool settings
    await r.flushdb()
    yield r
    await r.flushdb()
    await r.aclose()


@pytest.fixture
def database_url():
    _require(DATABASE_URL, 5432)
    return DATABASE_URL


@pytest.fixture
async def clean_db(database_url):
    """An empty schema for each test."""
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import create_async_engine

    eng = create_async_engine(database_url)
    async with eng.begin() as conn:
        await conn.execute(text("DROP SCHEMA public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))
    await eng.dispose()
    return database_url


@pytest.fixture
def qdrant_url():
    _require(QDRANT_URL, 6333)
    return QDRANT_URL


@pytest.fixture
def collection(qdrant_url):
    """A unique collection name, deleted afterwards."""
    import httpx

    name = f"it_{uuid.uuid4().hex[:8]}"
    yield name
    httpx.delete(f"{qdrant_url}/collections/{name}", timeout=10)
