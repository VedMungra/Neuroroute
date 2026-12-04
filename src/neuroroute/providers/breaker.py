"""Circuit breaker per model. Open after N consecutive outages, then let one probe through
after a cool-down.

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
        self.probe_at: float | None = None

    async def allow(self) -> bool:
        if self.opened_at is None:
            return True
        now = self.clock()
        if now - self.opened_at < self.reset_after:
            return False
        # half-open: exactly one probe at a time; another only if that one never reported
        if self.probe_at is None or now - self.probe_at >= self.reset_after:
            self.probe_at = now
            return True
        return False

    async def record_success(self) -> None:
        self.failures = 0
        self.opened_at = self.probe_at = None

    async def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.opened_at, self.probe_at = self.clock(), None

    async def state(self) -> str:  # read-only: does not claim the probe
        if self.opened_at is None:
            return "closed"
        return "open" if self.clock() - self.opened_at < self.reset_after else "half_open"


class RedisBreaker:
    def __init__(
        self, redis: Redis, provider: str, failure_threshold: int = 3, reset_after_s: float = 30
    ):
        self.r = redis
        self.k_fail = f"nr:breaker:{provider}:failures"
        self.k_open = f"nr:breaker:{provider}:opened_at"
        self.k_probe = f"nr:breaker:{provider}:probe"
        self.threshold = failure_threshold
        self.reset_after = reset_after_s

    async def allow(self) -> bool:
        opened = await self.r.get(self.k_open)
        if opened is None:
            return True
        if time.time() - float(opened) < self.reset_after:
            return False
        # half-open: one probe across all replicas (SET NX); it expires if never reported
        ttl_ms = max(1, int(self.reset_after * 1000))
        return bool(await self.r.set(self.k_probe, "1", nx=True, px=ttl_ms))

    async def record_success(self) -> None:
        await self.r.delete(self.k_fail, self.k_open, self.k_probe)

    async def record_failure(self) -> None:
        n = await self.r.incr(self.k_fail)
        await self.r.expire(self.k_fail, int(self.reset_after * 4))
        if n >= self.threshold:
            await self.r.set(self.k_open, str(time.time()))
            await self.r.delete(self.k_probe)

    async def state(self) -> str:  # read-only: does not claim the probe
        opened = await self.r.get(self.k_open)
        if opened is None:
            return "closed"
        return "open" if time.time() - float(opened) < self.reset_after else "half_open"
