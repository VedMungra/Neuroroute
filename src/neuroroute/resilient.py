"""Keep answering when Redis stops.

Redis holds state the replicas share: the response cache, the rate limiter, the circuit
breakers and the daily spend. None of it is needed to answer a question. If Redis stops
responding mid-run, each part switches to its in-memory twin (state for this replica only),
logs the outage once, tries Redis again every few seconds, and switches back when it answers.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any

from redis.exceptions import RedisError

from neuroroute.logs import log

REDIS_ERRORS = (RedisError, OSError, asyncio.TimeoutError)


class Resilient:
    """Calls a method on `primary` (Redis-backed); on a Redis error, the same method on
    `fallback` (in memory). While Redis is down, the primary is tried at most once every
    `retry_after_s`, so requests don't each wait for a failing connection."""

    def __init__(
        self,
        primary: Any,
        fallback: Any,
        name: str,
        retry_after_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._primary = primary
        self._fallback = fallback
        self._name = name
        self._retry_after = retry_after_s
        self._clock = clock
        self._down_since: float | None = None
        self._last_try = 0.0

    @property
    def using_fallback(self) -> bool:
        return self._down_since is not None

    def __getattr__(self, method: str) -> Callable[..., Any]:
        primary = getattr(self._primary, method)
        fallback = getattr(self._fallback, method)

        async def call(*args: Any, **kwargs: Any) -> Any:
            now = self._clock()
            if self._down_since is not None and now - self._last_try < self._retry_after:
                return await fallback(*args, **kwargs)
            self._last_try = now
            try:
                out = await primary(*args, **kwargs)
            except REDIS_ERRORS as e:
                if self._down_since is None:
                    self._down_since = now
                    log.warning("redis_down_using_memory", part=self._name, error=str(e)[:200])
                return await fallback(*args, **kwargs)
            if self._down_since is not None:
                log.info("redis_back", part=self._name, down_s=round(now - self._down_since, 1))
                self._down_since = None
            return out

        return call
