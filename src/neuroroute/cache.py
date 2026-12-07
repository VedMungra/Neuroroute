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


def cache_key(query: str, mode: str, prefix: str = "nr:cache") -> str:
    raw = f"v{CACHE_VERSION}|{mode}|{cache_text(query)}"
    return f"{prefix}:" + hashlib.sha256(raw.encode()).hexdigest()


# The last confident answer to each question, kept a week and served only when every model
# provider fails, marked as such (stale-if-error); see Engine._last_good.
LAST_GOOD_PREFIX = "nr:last"


class ResponseCache(Protocol):
    async def get(self, query: str, mode: str) -> dict[str, Any] | None: ...
    async def set(
        self, query: str, mode: str, value: dict[str, Any], ttl_s: int | None = None
    ) -> None: ...
    async def delete(self, query: str, mode: str) -> bool: ...


class NoCache:
    async def get(self, query: str, mode: str) -> dict[str, Any] | None:
        return None

    async def set(
        self, query: str, mode: str, value: dict[str, Any], ttl_s: int | None = None
    ) -> None:
        return None

    async def delete(self, query: str, mode: str) -> bool:
        return False


class MemoryCache:
    def __init__(self, ttl_s: int = 86400, max_items: int = 5000, prefix: str = "nr:cache"):
        self.ttl = ttl_s
        self.max = max_items
        self.prefix = prefix
        self._d: dict[str, tuple[float, dict]] = {}

    async def get(self, query: str, mode: str) -> dict[str, Any] | None:
        k = cache_key(query, mode, self.prefix)
        hit = self._d.get(k)
        if hit is None or hit[0] < time.time():
            return None
        return hit[1]

    async def set(
        self, query: str, mode: str, value: dict[str, Any], ttl_s: int | None = None
    ) -> None:
        """`ttl_s` overrides the cache's lifetime for this entry (web answers: one hour)."""
        if len(self._d) >= self.max:
            self._d.pop(next(iter(self._d)))
        ttl = self.ttl if ttl_s is None else ttl_s
        self._d[cache_key(query, mode, self.prefix)] = (time.time() + ttl, value)

    async def delete(self, query: str, mode: str) -> bool:
        """Forget an answer (marked wrong by the asker). True if there was one."""
        return self._d.pop(cache_key(query, mode, self.prefix), None) is not None


class RedisCache:
    def __init__(self, redis: Redis, ttl_s: int = 86400, prefix: str = "nr:cache"):
        self.r = redis
        self.ttl = ttl_s
        self.prefix = prefix

    async def get(self, query: str, mode: str) -> dict[str, Any] | None:
        raw = await self.r.get(cache_key(query, mode, self.prefix))
        return json.loads(raw) if raw else None

    async def set(
        self, query: str, mode: str, value: dict[str, Any], ttl_s: int | None = None
    ) -> None:
        ttl = self.ttl if ttl_s is None else ttl_s
        await self.r.set(cache_key(query, mode, self.prefix), json.dumps(value), ex=ttl)

    async def delete(self, query: str, mode: str) -> bool:
        return bool(await self.r.delete(cache_key(query, mode, self.prefix)))
