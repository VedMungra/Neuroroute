"""Tavily web search for current-events questions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import httpx

TAVILY_URL = "https://api.tavily.com/search"


@dataclass
class WebResult:
    title: str
    url: str
    content: str
    published: str | None = None


class WebSearch:
    def __init__(self, api_key: str, client: httpx.AsyncClient | None = None, timeout: float = 15):
        self.api_key = api_key
        self.client = client or httpx.AsyncClient(timeout=timeout)

    async def search(
        self,
        query: str,
        max_results: int = 4,
        recent_window: str | None = None,
        on_call: Callable[[], None] | None = None,
    ) -> list[WebResult]:
        """recent_window ("day" ... "year") searches news from that window first. Open-web
        results for "who won the latest X" are often old explainers; news results carry a
        publish date. Falls back to the open web if the news search finds nothing.
        on_call runs once per Tavily request that succeeds, so the caller counts billed
        searches only: a refused request (such as 432, plan usage limit) is not charged."""
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY is not set")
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
