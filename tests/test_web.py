"""Web route: recent questions search recent news, and the prompt carries today's date."""

from datetime import date

import httpx
import respx

from neuroroute.eval.harness import CachedWebSearch
from neuroroute.providers.replay import ReplayCache
from neuroroute.router.features import is_time_sensitive
from neuroroute.routes import Executor, plan_for_route
from neuroroute.tools.web import TAVILY_URL, WebSearch
from neuroroute.trace import Trace

from .conftest import FakeRetriever, FakeWeb

PINNED = date(2026, 12, 2)


def test_time_sensitive_queries():
    assert is_time_sensitive("Who won the most recent FIFA World Cup final?")
    assert is_time_sensitive("Who won the 2026 World Cup?")
    assert is_time_sensitive("What is the latest iPhone?")
    assert not is_time_sensitive("Who wrote Pride and Prejudice?")


async def _run_web(cfg, gateway, query):
    web = FakeWeb()
    ex = Executor(cfg, gateway, FakeRetriever(), web, today=lambda: PINNED)
    trace = Trace(query, "auto")
    await ex.run(plan_for_route(cfg, "small_web"), query, trace)
    return web, trace


async def test_recent_question_searches_recent_news_with_dated_prompt(cfg, gateway, providers):
    web, trace = await _run_web(cfg, gateway, "Who won the most recent World Cup final?")
    assert web.calls[0]["recent_window"] == cfg.routing.web.recent_window == "year"
    system = providers["groq"].calls[0]["system"]
    assert "Today's date is 2026-12-02" in system
    tool = next(s for s in trace.steps if s.kind == "tool")
    assert tool.detail["recent_window"] == "year"


async def test_timeless_question_searches_open_web(cfg, gateway, providers):
    web, _ = await _run_web(cfg, gateway, "Who wrote Pride and Prejudice?")
    assert web.calls[0]["recent_window"] is None
    # The date still goes in: web context alone can make the model unsure what "now" is.
    assert "2026-12-02" in providers["groq"].calls[0]["system"]


async def test_non_web_routes_keep_dateless_prompt(cfg, gateway, providers):
    ex = Executor(cfg, gateway, FakeRetriever(), FakeWeb(), today=lambda: PINNED)
    await ex.run(plan_for_route(cfg, "small_rag"), "What is the capital?", Trace("q", "auto"))
    assert "Today's date" not in providers["groq"].calls[0]["system"]


def _result(title):
    return {"title": title, "url": "https://x.test", "content": "c", "published_date": "2026"}


@respx.mock
async def test_recent_search_uses_news_then_falls_back():
    route = respx.post(TAVILY_URL).mock(
        side_effect=[
            httpx.Response(200, json={"results": []}),  # news: nothing in the window
            httpx.Response(200, json={"results": [_result("open web")]}),
        ]
    )
    res = await WebSearch("k").search("latest x", 4, recent_window="year")
    assert [r.title for r in res] == ["open web"]
    import json

    bodies = [json.loads(c.request.content) for c in route.calls]
    assert bodies[0]["topic"] == "news" and bodies[0]["time_range"] == "year"
    assert bodies[1]["topic"] == "general" and "time_range" not in bodies[1]


@respx.mock
async def test_recent_search_returns_news_when_found():
    route = respx.post(TAVILY_URL).mock(
        return_value=httpx.Response(200, json={"results": [_result("news")]})
    )
    res = await WebSearch("k").search("latest x", 4, recent_window="year")
    assert [r.title for r in res] == ["news"] and route.call_count == 1


async def test_eval_web_cache_keys_on_window(tmp_path):
    inner = FakeWeb()
    cached = CachedWebSearch(inner, ReplayCache(tmp_path / "r.sqlite"))
    await cached.search("q", 4)
    await cached.search("q", 4)
    await cached.search("q", 4, recent_window="year")
    assert [c["recent_window"] for c in inner.calls] == [None, "year"]


@respx.mock
async def test_refused_search_is_not_billed_but_accepted_ones_are():
    """Tavily refuses a search over the plan's limit with 432 and does not charge for it."""
    respx.post(TAVILY_URL).mock(return_value=httpx.Response(432, json={"detail": "usage limit"}))
    calls = []
    try:
        await WebSearch("k", wikipedia_fallback=False).search(
            "who won", 4, on_call=lambda: calls.append(1)
        )
    except httpx.HTTPStatusError as e:
        assert e.response.status_code == 432
    assert calls == []  # refused: nothing to bill

    respx.post(TAVILY_URL).mock(return_value=httpx.Response(200, json={"results": [_result("ok")]}))
    await WebSearch("k").search("who won", 4, on_call=lambda: calls.append(1))
    assert calls == [1]


WIKI = {
    "query": {
        "pages": [
            {"index": 2, "title": "Second", "fullurl": "https://en.wikipedia.org/wiki/B",
             "extract": "Second article."},
            {"index": 1, "title": "First", "fullurl": "https://en.wikipedia.org/wiki/A",
             "extract": "First article."},
            {"index": 3, "title": "Empty", "fullurl": "https://en.wikipedia.org/wiki/C"},
        ]
    }
}  # fmt: skip


@respx.mock
async def test_refused_tavily_falls_back_to_wikipedia_for_free_and_pauses():
    from neuroroute.tools.web import WIKIPEDIA_URL

    tavily = respx.post(TAVILY_URL).mock(return_value=httpx.Response(432, json={}))
    wiki = respx.get(WIKIPEDIA_URL).mock(return_value=httpx.Response(200, json=WIKI))
    calls, now = [], [0.0]
    web = WebSearch("k", clock=lambda: now[0])
    res = await web.search("who won", 4, on_call=lambda: calls.append(1))
    assert [r.title for r in res] == ["First", "Second"]  # search order, empty extracts dropped
    assert all(r.source == "wikipedia" for r in res) and calls == []  # free: nothing billed
    assert "llm-router" in wiki.calls[0].request.headers["user-agent"]
    # Refused once: Tavily is skipped for a while instead of refusing every request.
    await web.search("who won again", 4)
    assert tavily.call_count == 1 and wiki.call_count == 2
    now[0] = 601.0
    await web.search("and again", 4)
    assert tavily.call_count == 2


@respx.mock
async def test_search_limit_or_no_key_goes_straight_to_wikipedia():
    from neuroroute.tools.web import WIKIPEDIA_URL

    tavily = respx.post(TAVILY_URL).mock(return_value=httpx.Response(200, json={"results": []}))
    respx.get(WIKIPEDIA_URL).mock(return_value=httpx.Response(200, json=WIKI))
    assert (await WebSearch("k").search("q", 4, paid=False))[0].source == "wikipedia"
    assert (await WebSearch("").search("q", 4))[0].source == "wikipedia"
    assert tavily.call_count == 0
    # Tavily finds nothing: Wikipedia is tried too.
    respx.post(TAVILY_URL).mock(return_value=httpx.Response(200, json={"results": []}))
    assert (await WebSearch("k").search("q", 4))[0].source == "wikipedia"


def test_wikipedia_user_agent_carries_the_configured_contact():
    assert "(ops@example.org)" in WebSearch("k", contact="ops@example.org").user_agent
    assert "llm-router/1.0" in WebSearch("k").user_agent
