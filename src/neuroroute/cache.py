"""Response cache: the cheapest route is the call you don't make."""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Protocol

from redis.asyncio import Redis

from neuroroute.answers import plain

# Bump to start a fresh cache when answers would change (scorer, prompts, routing).
CACHE_VERSION = "3"
_TRAILING = re.compile(r"[\s?.!,;:]+$")


def cache_text(query: str) -> str:
    """The question as the cache sees it: case, spacing, typographic characters and trailing
    punctuation do not matter, but everything inside does ("2+2" and "22" stay apart). The
    scoring normaliser cannot be used here: it drops every punctuation character. A "!" right
    after a digit is a factorial, not an exclamation: "What is 5!" (120) is not "What is 5"."""
    s = " ".join(plain(query).casefold().split())
    m = _TRAILING.search(s)
    if m is None:
        return s
    cut = m.start()
    if cut and s[cut - 1].isdigit():
        while cut < len(s) and s[cut] == "!":
            cut += 1
    return s[:cut]


def cache_key(query: str, mode: str) -> str:
    raw = f"v{CACHE_VERSION}|{mode}|{cache_text(query)}"
    return "nr:cache:" + hashlib.sha256(raw.encode()).hexdigest()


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
