"""Redis stopping mid-run must not stop answers: each Redis-backed part falls back to memory."""

import pytest
from redis.asyncio import Redis
from redis.exceptions import ConnectionError as RedisConnectionError

from neuroroute.budget import MemoryTokenBucket, RedisTokenBucket
from neuroroute.cache import MemoryCache, RedisCache
from neuroroute.resilient import RedisOutage, Resilient
from tests.conftest import make_engine


class Flaky:
    def __init__(self):
        self.down = False
        self.calls = 0

    async def get(self, key):
        self.calls += 1
        if self.down:
            raise RedisConnectionError("Connection refused")
        return "redis"

    async def boom(self):
        raise ValueError("a bug, not an outage")


class Memory:
    async def get(self, key):
        return "memory"

    async def boom(self):
        return "memory"


async def test_falls_back_while_redis_is_down_and_returns_when_it_is_back():
    now = [0.0]
    redis, memory = Flaky(), Memory()
    r = Resilient(redis, memory, "cache", retry_after_s=5, clock=lambda: now[0])
    assert await r.get("k") == "redis" and not r.using_fallback

    redis.down = True
    assert await r.get("k") == "memory" and r.using_fallback
    tried = redis.calls
    now[0] = 2.0
    assert await r.get("k") == "memory"
    assert redis.calls == tried  # not retried inside the 5 s window: no wait per request

    redis.down = False
    now[0] = 6.0
    assert await r.get("k") == "redis" and not r.using_fallback


async def test_parts_on_one_redis_share_the_outage_so_a_request_waits_once():
    """The cache finds Redis down: the rate limiter and the breaker go straight to memory
    instead of each waiting for their own timeout (seven parts once cost about 7 s)."""
    now = [0.0]
    outage = RedisOutage(retry_after_s=5, clock=lambda: now[0])
    redis = Flaky()
    redis.down = True
    parts = [Resilient(redis, Memory(), name, outage=outage) for name in ("cache", "rate", "brk")]
    assert [await p.get("k") for p in parts] == ["memory"] * 3
    assert redis.calls == 1  # only the first part tried Redis
    assert all(p.using_fallback for p in parts)

    redis.down = False
    now[0] = 6.0
    assert await parts[2].get("k") == "redis"  # one retry brings every part back
    assert not parts[0].using_fallback and await parts[0].get("k") == "redis"


async def test_other_errors_are_not_hidden():
    r = Resilient(Flaky(), Memory(), "cache")
    with pytest.raises(ValueError):
        await r.boom()


async def test_a_dead_redis_still_answers_through_the_engine(cfg, gateway):
    # A real client to a port nothing listens on: the real redis-py errors, offline.
    dead = Redis.from_url("redis://127.0.0.1:1", socket_connect_timeout=0.5, socket_timeout=0.5)
    try:
        eng = make_engine(
            cfg,
            gateway,
            cache=Resilient(RedisCache(dead), MemoryCache(), "cache"),
            bucket=Resilient(RedisTokenBucket(dead, 60, 2), MemoryTokenBucket(60, 2), "rate"),
        )
        first = await eng.answer("What is the capital of France?", "auto")
        again = await eng.answer("What is the capital of France?", "auto")
        assert first.answer and not first.cached
        assert again.cached  # the in-memory cache took over
    finally:
        await dead.aclose()
