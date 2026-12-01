"""Circuit breaker per provider. Open after N consecutive failures, probe after a cool-down.

The Redis variant shares state across API replicas, so one replica's failures open the
circuit for all of them.
"""

from __future__ import annotations

import time
from typing import Protocol

from redis.asyncio import Redis


class Breaker(Protocol):
    async def allow(self) -> bool: ...
    async def record_success(self) -> None: ...
    async def record_failure(self) -> None: ...
    async def state(self) -> str: ...


class MemoryBreaker:
    def __init__(self, failure_threshold: int = 3, reset_after_s: float = 30, clock=time.monotonic):
        self.threshold = failure_threshold
        self.reset_after = reset_after_s
        self.clock = clock
        self.failures = 0
        self.opened_at: float | None = None

    async def allow(self) -> bool:
        if self.opened_at is None:
            return True
        # half-open: let a probe through once the cool-down has passed
        return self.clock() - self.opened_at >= self.reset_after

    async def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    async def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at = self.clock()

    async def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if await self.allow() else "open"


class RedisBreaker:
    def __init__(
        self, redis: Redis, provider: str, failure_threshold: int = 3, reset_after_s: float = 30
    ):
        self.r = redis
        self.k_fail = f"nr:breaker:{provider}:failures"
        self.k_open = f"nr:breaker:{provider}:opened_at"
        self.threshold = failure_threshold
        self.reset_after = reset_after_s

    async def allow(self) -> bool:
        opened = await self.r.get(self.k_open)
        if opened is None:
            return True
        return time.time() - float(opened) >= self.reset_after

    async def record_success(self) -> None:
        await self.r.delete(self.k_fail, self.k_open)

    async def record_failure(self) -> None:
        n = await self.r.incr(self.k_fail)
        await self.r.expire(self.k_fail, int(self.reset_after * 4))
        if n >= self.threshold:
            await self.r.set(self.k_open, str(time.time()))

    async def state(self) -> str:
        if await self.r.get(self.k_open) is None:
            return "closed"
        return "half_open" if await self.allow() else "open"
