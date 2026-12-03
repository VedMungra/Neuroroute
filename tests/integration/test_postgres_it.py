"""Real Postgres: the migrations the API runs at start-up, and the trace store behind the
dashboard."""

import asyncio
import os

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import create_async_engine

from neuroroute.db.store import TraceStore, trace_to_dict
from neuroroute.settings import get_settings
from tests.conftest import make_engine


def _alembic(url: str, *steps: tuple[str, str]) -> None:
    old = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = url
    get_settings.cache_clear()
    try:
        cfg = Config("alembic.ini")
        for action, rev in steps:
            getattr(command, action)(cfg, rev)
    finally:
        if old is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = old
        get_settings.cache_clear()


async def _tables(url: str) -> set[str]:
    eng = create_async_engine(url)
    async with eng.connect() as conn:
        names = await conn.run_sync(lambda c: set(inspect(c).get_table_names()))
    await eng.dispose()
    return names


def test_migrations_upgrade_downgrade_upgrade(clean_db):
    """The same path a deploy takes (upgrade head), plus rollback, on a real Postgres."""
    _alembic(clean_db, ("upgrade", "head"))
    assert {"traces", "steps", "alembic_version"} <= asyncio.run(_tables(clean_db))
    _alembic(clean_db, ("downgrade", "base"))
    assert asyncio.run(_tables(clean_db)) == {"alembic_version"}
    _alembic(clean_db, ("upgrade", "head"))
    assert {"traces", "steps"} <= asyncio.run(_tables(clean_db))


async def test_traces_round_trip_through_postgres(clean_db, cfg, gateway):
    store = TraceStore(clean_db)
    await store.init()
    assert await store.healthy()
    eng = make_engine(cfg, gateway, store=store)
    res = await eng.answer("What is the capital of France?", "auto")

    row = await store.get(res.trace_id)
    d = trace_to_dict(row)
    assert d["answer"] == res.answer and d["route"] == "small"
    assert [s["kind"] for s in d["steps"]] == [s["kind"] for s in res.steps]
    assert d["router_probs"] and isinstance(d["steps"][0]["detail"], dict)
    assert [t.id for t in await store.recent(10)] == [res.trace_id]

    m = await store.metrics()
    assert m["requests"] == 1 and m["answered"] == 1
    await store.engine.dispose()


async def test_concurrent_writes_all_land(clean_db, cfg, gateway):
    store = TraceStore(clean_db)
    await store.init()
    eng = make_engine(cfg, gateway, store=store)
    results = await asyncio.gather(*[eng.answer(f"Question {i}?", "small") for i in range(25)])
    assert len(await store.recent(100)) == 25
    assert all(await asyncio.gather(*[store.get(r.trace_id) for r in results]))
    await store.engine.dispose()


async def test_health_is_false_when_postgres_is_unreachable():
    store = TraceStore("postgresql+asyncpg://neuroroute:neuroroute@localhost:1/none")
    assert not await store.healthy()
    await store.engine.dispose()
