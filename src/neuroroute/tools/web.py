"""Web search for current-events questions: Tavily, with Wikipedia as a free fallback."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx

from neuroroute.logs import log

TAVILY_URL = "https://api.tavily.com/search"
WIKIPEDIA_URL = "https://en.wikipedia.org/w/api.php"
# Wikipedia asks API clients for a descriptive User-Agent with contact details
# (https://w.wiki/4wJS); the contact comes from WEB_SEARCH_CONTACT.
WIKIPEDIA_USER_AGENT = "llm-router/1.0 (open-source; httpx)"


def wikipedia_user_agent(contact: str = "") -> str:
    return f"llm-router/1.0 ({contact}) httpx" if contact else WIKIPEDIA_USER_AGENT


# After Tavily refuses a search (out of quota, bad key, rate limited), skip it this long and
# go straight to Wikipedia instead of waiting on a refusal every request.
TAVILY_PAUSE_S = 600


@dataclass
class WebResult:
    title: str
    url: str
    content: str
    published: str | None = None
    source: str = "tavily"  # tavily (billed) | wikipedia (free)


class WebSearch:
    def __init__(
        self,
        api_key: str,
        client: httpx.AsyncClient | None = None,
        timeout: float = 15,
        wikipedia_fallback: bool = True,
        clock: Callable[[], float] = time.monotonic,
        contact: str = "",
    ):
        self.api_key = api_key
        self.user_agent = wikipedia_user_agent(contact)
        self.client = client or httpx.AsyncClient(timeout=timeout)
        # True: a search that Tavily cannot do (no key, refused, failed, found nothing, or
        # today's search limit used up) goes to Wikipedia, which is free.
        self.free_fallback = wikipedia_fallback
        self._clock = clock
        self._tavily_paused_until = 0.0

    async def search(
        self,
        query: str,
        max_results: int = 4,
        recent_window: str | None = None,
        on_call: Callable[[], None] | None = None,
        paid: bool = True,
    ) -> list[WebResult]:
        """recent_window ("day" ... "year") searches news from that window first. Open-web
        results for "who won the latest X" are often old explainers; news results carry a
        publish date. Falls back to the open web if the news search finds nothing.
        on_call runs once per Tavily request that succeeds, so the caller counts billed
        searches only: a refused request (such as 432, plan usage limit) is not charged, and
        Wikipedia is free. paid=False (today's search limit is used up) skips Tavily."""
        use_tavily = paid and bool(self.api_key) and self._clock() >= self._tavily_paused_until
        if use_tavily:
            try:
                res = await self._tavily(query, max_results, recent_window, on_call)
                if res or not self.free_fallback:
                    return res
            except httpx.HTTPError as e:
                if not self.free_fallback:
                    raise
                status = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else None
                if status is not None and 400 <= status < 500:
                    self._tavily_paused_until = self._clock() + TAVILY_PAUSE_S
                log.warning("tavily_failed_using_wikipedia", status=status, error=str(e)[:120])
        elif not self.free_fallback:
            raise RuntimeError("TAVILY_API_KEY is not set" if not self.api_key else "paused")
        return await self.wikipedia(query, max_results)

    async def _tavily(
        self,
        query: str,
        max_results: int,
        recent_window: str | None,
        on_call: Callable[[], None] | None,
    ) -> list[WebResult]:
        if recent_window:
            res = await self._post(
                query, max_results, on_call, topic="news", time_range=recent_window
            )
            if res:
                return res
        return await self._post(query, max_results, on_call, topic="general")

    async def _post(
        self,
        query: str,
        max_results: int,
        on_call: Callable[[], None] | None = None,
        **opts: str,
    ) -> list[WebResult]:
        r = await self.client.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"query": query, "max_results": max_results, "search_depth": "basic", **opts},
        )
        r.raise_for_status()
        if on_call is not None:
            on_call()  # only an accepted request is billed
        return [
            WebResult(
                title=x.get("title", ""),
                url=x.get("url", ""),
                content=x.get("content", ""),
                published=x.get("published_date"),
            )
            for x in r.json().get("results", [])
        ]

    async def wikipedia(self, query: str, max_results: int = 4) -> list[WebResult]:
        """The intro of the best-matching Wikipedia articles, in search order. Free, with no
        key; good for facts, weaker than a news search for this week's events."""
        r = await self.client.get(
            WIKIPEDIA_URL,
            headers={"User-Agent": self.user_agent},
            params={
                "action": "query",
                "format": "json",
                "formatversion": "2",
                "generator": "search",
                "gsrsearch": query,
                "gsrlimit": str(max_results),
                "prop": "extracts|info",
                "exintro": "1",
                "explaintext": "1",
                "exlimit": "max",
                "inprop": "url",
                "redirects": "1",
            },
        )
        r.raise_for_status()
        pages = sorted(r.json().get("query", {}).get("pages", []), key=lambda p: p.get("index", 0))
        return [
            WebResult(
                title=p.get("title", ""),
                url=p.get("fullurl", ""),
                content=p.get("extract", ""),
                source="wikipedia",
            )
            for p in pages
            if p.get("extract")
        ]
