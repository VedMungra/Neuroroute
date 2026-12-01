"""Response cache: the cheapest route is the call you don't make."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Protocol

from redis.asyncio import Redis

from neuroroute.answers import normalize


def cache_key(query: str, mode: str) -> str:
    return "nr:cache:" + hashlib.sha256(f"{mode}|{normalize(query)}".encode()).hexdigest()


class ResponseCache(Protocol):
    async def get(self, query: str, mode: str) -> dict[str, Any] | None: ...
    async def set(self, query: str, mode: str, value: dict[str, Any]) -> None: ...


class NoCache:
    async def get(self, query: str, mode: str) -> dict[str, Any] | None:
        return None

    async def set(self, query: str, mode: str, value: dict[str, Any]) -> None:
        return None


class MemoryCache:
    def __init__(self, ttl_s: int = 86400, max_items: int = 5000):
        self.ttl = ttl_s
        self.max = max_items
        self._d: dict[str, tuple[float, dict]] = {}

    async def get(self, query: str, mode: str) -> dict[str, Any] | None:
        k = cache_key(query, mode)
        hit = self._d.get(k)
        if hit is None or hit[0] < time.time():
            return None
        return hit[1]

    async def set(self, query: str, mode: str, value: dict[str, Any]) -> None:
        if len(self._d) >= self.max:
            self._d.pop(next(iter(self._d)))
        self._d[cache_key(query, mode)] = (time.time() + self.ttl, value)


class RedisCache:
    def __init__(self, redis: Redis, ttl_s: int = 86400):
        self.r = redis
        self.ttl = ttl_s

    async def get(self, query: str, mode: str) -> dict[str, Any] | None:
        raw = await self.r.get(cache_key(query, mode))
        return json.loads(raw) if raw else None

    async def set(self, query: str, mode: str, value: dict[str, Any]) -> None:
        await self.r.set(cache_key(query, mode), json.dumps(value), ex=self.ttl)
