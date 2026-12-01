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
