"""Shared state in real Redis: the guarantees that hold across API replicas."""

import asyncio

import pytest

from neuroroute.budget import RedisDailySpend, RedisTokenBucket
from neuroroute.cache import RedisCache
from neuroroute.providers.breaker import RedisBreaker


async def test_token_bucket_is_atomic_under_concurrency(redis):
    """50 simultaneous requests against a bucket of 10: exactly 10 get through, because the
    refill-and-take runs as one Lua script."""
    tb = RedisTokenBucket(redis, capacity=10, refill_per_s=0.0001)
    granted = await asyncio.gather(*[tb.acquire("burst") for _ in range(50)])
    assert sum(granted) == 10


async def test_two_replicas_share_one_bucket(redis):
    a = RedisTokenBucket(redis, capacity=4, refill_per_s=0.0001)
    b = RedisTokenBucket(redis, capacity=4, refill_per_s=0.0001)
    got = [await a.acquire(), await b.acquire(), await a.acquire(), await b.acquire()]
    assert all(got)
    assert not await a.acquire() and not await b.acquire()


async def test_daily_spend_adds_up_exactly_under_concurrency(redis):
    s = RedisDailySpend(redis, day=lambda: "2026-12-03")
    await asyncio.gather(*[s.add(0.01) for _ in range(200)])
    assert await s.spent() == pytest.approx(2.0)
    assert 0 < await redis.ttl("nr:spend:2026-12-03") <= 2 * 86400


async def test_breaker_opened_by_one_replica_is_open_for_all(redis):
    a = RedisBreaker(redis, "groq", failure_threshold=3, reset_after_s=60)
    b = RedisBreaker(redis, "groq", failure_threshold=3, reset_after_s=60)
    for _ in range(3):
        await a.record_failure()
    assert await b.state() == "open" and not await b.allow()
    await b.record_success()
    assert await a.state() == "closed" and await a.allow()


async def test_breaker_half_opens_after_the_cool_down(redis):
    br = RedisBreaker(redis, "openrouter", failure_threshold=1, reset_after_s=0.2)
    await br.record_failure()
    assert await br.state() == "open"
    await asyncio.sleep(0.3)
    assert await br.state() == "half_open" and await br.allow()


async def test_response_cache_round_trip_and_expiry(redis):
    c = RedisCache(redis, ttl_s=1)
    await c.set("What is the capital of France?", "auto", {"answer": "Paris"})
    assert (await c.get("what is the capital of france", "auto"))["answer"] == "Paris"
    assert await c.get("what is the capital of france", "fixed") is None
    await asyncio.sleep(1.5)
    assert await c.get("What is the capital of France?", "auto") is None
