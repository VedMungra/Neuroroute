"""Keep answering when Redis stops.

Redis holds state the replicas share: the response cache, the rate limiter, the circuit
breakers, the daily spend and search counters. None of it is needed to answer a question. If
Redis stops responding mid-run, each part switches to its in-memory twin (state for this
replica only), logs the outage once, tries Redis again every few seconds, and switches back
when it answers.

Parts that use the same Redis share one `RedisOutage`: the first part to find Redis down
switches all of them to memory, so a request waits for one timeout, not one per part (with
seven parts, a hung Redis used to cost the first request about seven seconds).
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from redis.exceptions import RedisError

from neuroroute.logs import log

REDIS_ERRORS = (RedisError, OSError, asyncio.TimeoutError)


class RedisOutage:
    """Whether a Redis server is down, shared by every part that uses it. While it is down,
    Redis is tried again at most once every `retry_after_s`, by whichever part comes first."""

    def __init__(self, retry_after_s: float = 5.0, clock: Callable[[], float] = time.monotonic):
        self.retry_after = retry_after_s
        self.clock = clock
        self.down_since: float | None = None
        self.last_try = 0.0

    def skip(self, now: float) -> bool:
        """True: use memory without trying Redis (down, and tried recently)."""
        return self.down_since is not None and now - self.last_try < self.retry_after

    def failed(self, now: float, part: str, error: Exception) -> None:
        if self.down_since is None:
            self.down_since = now
            log.warning("redis_down_using_memory", part=part, error=str(error)[:200])

    def answered(self, now: float, part: str) -> None:
        if self.down_since is not None:
            log.info("redis_back", part=part, down_s=round(now - self.down_since, 1))
            self.down_since = None


class Resilient:
    """Calls a method on `primary` (Redis-backed); on a Redis error, the same method on
    `fallback` (in memory). While Redis is down, the primary is tried at most once every
    `retry_after_s`, so requests don't each wait for a failing connection. Pass the same
    `outage` to every part on one Redis; without one, the part tracks Redis on its own."""

    def __init__(
        self,
        primary: Any,
        fallback: Any,
        name: str,
        retry_after_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
        outage: RedisOutage | None = None,
    ):
        self._primary = primary
        self._fallback = fallback
        self._name = name
        self._outage = outage or RedisOutage(retry_after_s, clock)

    @property
    def using_fallback(self) -> bool:
        return self._outage.down_since is not None

    def __getattr__(self, method: str) -> Callable[..., Any]:
        primary = getattr(self._primary, method)
        fallback = getattr(self._fallback, method)
        outage = self._outage

        async def call(*args: Any, **kwargs: Any) -> Any:
            now = outage.clock()
            if outage.skip(now):
                return await fallback(*args, **kwargs)
            outage.last_try = now
            try:
                out = await primary(*args, **kwargs)
            except REDIS_ERRORS as e:
                outage.failed(now, self._name, e)
                return await fallback(*args, **kwargs)
            outage.answered(now, self._name)
            return out

        return call
