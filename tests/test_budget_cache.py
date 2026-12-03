import pytest

from neuroroute.budget import MemoryTokenBucket, RedisTokenBucket, RequestBudget
from neuroroute.cache import MemoryCache, RedisCache


def test_request_budget_cost_and_latency_caps():
    t = {"now": 0.0}
    b = RequestBudget(max_usd=0.01, max_ms=1000, clock=lambda: t["now"])
    assert b.allows(0.004, 0.005)[0]
    ok, why = b.allows(0.006, 0.005)
    assert not ok and "cost cap" in why
    t["now"] = 1.5
    ok, why = b.allows(0.0, 0.0)
    assert not ok and "latency cap" in why


async def test_memory_token_bucket_refills():
    t = {"now": 0.0}
    tb = MemoryTokenBucket(capacity=2, refill_per_s=1, clock=lambda: t["now"])
    assert await tb.acquire() and await tb.acquire()
    assert not await tb.acquire()
    t["now"] = 1.0
    assert await tb.acquire()


async def test_redis_token_bucket():
    fakeredis = pytest.importorskip("fakeredis")
    pytest.importorskip("lupa")  # fakeredis needs lupa for Lua scripts
    r = fakeredis.FakeAsyncRedis()
    tb = RedisTokenBucket(r, capacity=2, refill_per_s=0.001)
    assert await tb.acquire() and await tb.acquire()
    assert not await tb.acquire()


async def test_caches_normalise_query():
    for cache in (MemoryCache(), RedisCache(pytest.importorskip("fakeredis").FakeAsyncRedis())):
        await cache.set("What is the capital of France?", "auto", {"answer": "Paris"})
        assert (await cache.get("what is the capital of france", "auto"))["answer"] == "Paris"
        assert await cache.get("what is the capital of france", "fixed") is None


async def test_daily_spend_counts_per_utc_day():
    from neuroroute.budget import MemoryDailySpend, RedisDailySpend

    day = {"d": "2026-12-03"}
    r = pytest.importorskip("fakeredis").FakeAsyncRedis()
    for s in (MemoryDailySpend(day=lambda: day["d"]), RedisDailySpend(r, day=lambda: day["d"])):
        day["d"] = "2026-12-03"
        await s.add(0.25)
        await s.add(0.5)
        assert await s.spent() == pytest.approx(0.75)
        day["d"] = "2026-12-04"
        assert await s.spent() == 0.0
    assert 0 < await r.ttl("nr:spend:2026-12-03") <= 2 * 86400
