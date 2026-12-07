"""Per-request budget (cost and latency caps) and a shared token bucket for total load."""

from __future__ import annotations

import hashlib
import time
from typing import Protocol

from redis.asyncio import Redis


class RequestBudget:
    def __init__(self, max_usd: float, max_ms: float, clock=time.perf_counter):
        self.max_usd = max_usd
        self.max_ms = max_ms
        self.clock = clock
        self.t0 = clock()

    def elapsed_ms(self) -> float:
        return (self.clock() - self.t0) * 1000

    def remaining_ms(self) -> float:
        return max(0.0, self.max_ms - self.elapsed_ms())

    def allows(self, spent_usd: float, next_estimate_usd: float) -> tuple[bool, str]:
        if spent_usd + next_estimate_usd > self.max_usd:
            return False, (
                f"cost cap: ${spent_usd:.5f} spent + ${next_estimate_usd:.5f} "
                f"estimated > ${self.max_usd:.5f}"
            )
        if self.elapsed_ms() >= self.max_ms:
            return False, f"latency cap: {self.elapsed_ms():.0f} ms ≥ {self.max_ms:.0f} ms"
        return True, ""


class TokenBucket(Protocol):
    async def acquire(self, key: str = "global", tokens: float = 1) -> bool: ...


class MemoryTokenBucket:
    def __init__(self, capacity: float, refill_per_s: float, clock=time.monotonic):
        self.capacity = capacity
        self.rate = refill_per_s
        self.clock = clock
        self._state: dict[str, tuple[float, float]] = {}

    async def acquire(self, key: str = "global", tokens: float = 1) -> bool:
        now = self.clock()
        level, last = self._state.get(key, (self.capacity, now))
        level = min(self.capacity, level + (now - last) * self.rate)
        ok = level >= tokens
        self._state[key] = (level - tokens if ok else level, now)
        return ok


# Atomic refill-and-take, so every API replica shares one bucket.
_LUA = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local want = tonumber(ARGV[4])
local s = redis.call('HMGET', key, 'level', 'ts')
local level = tonumber(s[1]) or capacity
local ts = tonumber(s[2]) or now
level = math.min(capacity, level + (now - ts) * rate)
local ok = 0
if level >= want then level = level - want; ok = 1 end
redis.call('HSET', key, 'level', level, 'ts', now)
redis.call('EXPIRE', key, math.ceil(capacity / rate) + 60)
return ok
"""


def _utc_day() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


class DailySpend(Protocol):
    """Money spent today (UTC) across all requests: the cap that protects a public demo."""

    async def spent(self, who: str | None = None) -> float: ...
    async def add(self, usd: float, who: str | None = None) -> None: ...


def _who(who: str | None) -> str:
    """A visitor's key: a short hash, so client IPs are never stored in Redis."""
    return "" if who is None else ":c:" + hashlib.sha256(who.encode()).hexdigest()[:16]


class MemoryDailySpend:
    def __init__(self, day=_utc_day):
        self.day = day
        self._spent: dict[str, float] = {}

    async def spent(self, who: str | None = None) -> float:
        return self._spent.get(self.day() + _who(who), 0.0)

    async def add(self, usd: float, who: str | None = None) -> None:
        k = self.day() + _who(who)
        self._spent[k] = self._spent.get(k, 0.0) + usd


class RedisDailySpend:
    """One counter per UTC day, shared by every API replica. `prefix` keeps counters apart
    ("spend" for dollars, "searches" for web searches)."""

    def __init__(self, redis: Redis, day=_utc_day, prefix: str = "spend"):
        self.r = redis
        self.day = day
        self.prefix = prefix

    async def spent(self, who: str | None = None) -> float:
        return float(await self.r.get(f"nr:{self.prefix}:{self.day()}{_who(who)}") or 0.0)

    async def add(self, usd: float, who: str | None = None) -> None:
        key = f"nr:{self.prefix}:{self.day()}{_who(who)}"
        await self.r.incrbyfloat(key, usd)
        await self.r.expire(key, 2 * 86400)


class RedisTokenBucket:
    def __init__(self, redis: Redis, capacity: float, refill_per_s: float):
        self.r = redis
        self.capacity = capacity
        self.rate = refill_per_s
        self._script = redis.register_script(_LUA)

    async def acquire(self, key: str = "global", tokens: float = 1) -> bool:
        ok = await self._script(
            keys=[f"nr:bucket:{key}"], args=[self.capacity, self.rate, time.time(), tokens]
        )
        return bool(int(ok))
