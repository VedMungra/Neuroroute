"""Tavily web search for current-events questions."""

from __future__ import annotations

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

    async def search(self, query: str, max_results: int = 4) -> list[WebResult]:
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY is not set")
        r = await self.client.post(
            TAVILY_URL,
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "query": query,
                "max_results": max_results,
                "search_depth": "basic",
                "topic": "general",
            },
        )
        r.raise_for_status()
        return [
            WebResult(
                title=x.get("title", ""),
                url=x.get("url", ""),
                content=x.get("content", ""),
                published=x.get("published_date"),
            )
            for x in r.json().get("results", [])
        ]
