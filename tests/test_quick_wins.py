"""Web answers cached briefly, the last good answer when every provider fails, and free
Wikipedia search once Tavily's daily limit is used up."""

import pytest

from neuroroute.budget import MemoryDailySpend
from neuroroute.cache import MemoryCache
from neuroroute.providers.base import ProviderError
from neuroroute.providers.gateway import AllProvidersFailed
from tests.conftest import FakeWeb, make_engine


class SpyCache(MemoryCache):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.ttls: list[int | None] = []

    async def set(self, query, mode, value, ttl_s=None):
        self.ttls.append(ttl_s)
        await super().set(query, mode, value, ttl_s)


def _break(providers):
    for p in providers.values():
        p.fail_with = ProviderError("down", provider=p.name, retryable=False)
        p.fail_times = -1


async def test_answers_built_on_web_search_are_cached_for_an_hour_only(cfg, gateway):
    cache = SpyCache()
    web_q = dict.fromkeys(cfg.route_names, 0.3) | {"small_web": 0.95}
    eng = make_engine(cfg, gateway, probs=web_q, cache=cache)
    await eng.answer("Who won the latest race?", "auto")
    plain_q = dict.fromkeys(cfg.route_names, 0.95)
    eng2 = make_engine(cfg, gateway, probs=plain_q, cache=cache)
    await eng2.answer("What is the capital of France?", "auto")
    assert cache.ttls == [cfg.routing.cache.web_ttl_s, None]  # news an hour, the rest a day


async def test_last_good_answer_is_served_marked_when_every_provider_fails(cfg, gateway, providers):
    last = MemoryCache(prefix="nr:last")
    eng = make_engine(cfg, gateway, probs=dict.fromkeys(cfg.route_names, 0.95), last_good=last)
    first = await eng.answer("What is the capital of France?", "auto")
    assert not first.cached and first.answer

    _break(providers)
    res = await eng.answer("What is the capital of France?", "auto")
    assert res.answer == first.answer
    assert res.cached and res.fallback and res.low_confidence
    assert "every model provider failed" in res.reason and "saved just now" in res.reason

    with pytest.raises(AllProvidersFailed):  # nothing stored for this one: still an error
        await eng.answer("What is the capital of Peru?", "auto")


async def test_search_limit_used_up_searches_wikipedia_for_free(cfg, gateway):
    cfg.routing.web.daily_search_limit = 1
    cfg.routing.web.daily_search_limit_per_client = None
    probs = dict.fromkeys(cfg.route_names, 0.3) | {"small_web": 0.95}
    searches = MemoryDailySpend()
    eng = make_engine(cfg, gateway, probs=probs, searches=searches)
    web = FakeWeb(free_fallback=True)
    eng.executor.web = web

    await eng.answer("Who won the latest race?", "auto")
    second = await eng.answer("Who won the most recent final?", "auto")
    assert second.route == "small_web"  # still searched, now for free
    assert [c["paid"] for c in web.calls] == [True, False]
    assert await searches.spent() == 1  # only the Tavily search counts
    step = next(s for s in second.steps if s["name"] == "web_search")
    assert step["cost_usd"] == 0 and step["detail"]["provider"] == "wikipedia"
    assert "Wikipedia" in second.reason
