import pytest

from neuroroute.providers.base import ProviderError
from neuroroute.providers.breaker import MemoryBreaker
from neuroroute.providers.gateway import AllProvidersFailed, Gateway
from neuroroute.providers.replay import ReplayCache
from neuroroute.trace import Trace

MSG = [{"role": "user", "content": "hi"}]


async def test_retries_retryable_errors(gateway, providers):
    providers["groq"].fail_with = ProviderError("429", provider="groq", retryable=True)
    providers["groq"].fail_times = 1
    c = await gateway.complete("small", MSG)
    assert c.provider == "groq"
    assert len(providers["groq"].calls) == 2


async def test_falls_back_to_other_provider(gateway, providers):
    providers["groq"].fail_with = ProviderError("down", provider="groq", retryable=True)
    providers["groq"].fail_times = -1  # always
    trace = Trace("q", "auto")
    c = await gateway.complete("large", MSG, trace=trace)
    assert c.provider == "openrouter"
    kinds = [s.kind for s in trace.steps]
    assert kinds == ["fallback", "route"]
    assert trace.steps[-1].detail["fallback_from"] == "large"


async def test_circuit_opens_and_skips_provider(cfg, providers):
    t = {"now": 0.0}
    gw = Gateway(
        cfg,
        providers,
        breaker_factory=lambda name: MemoryBreaker(2, 30, clock=lambda: t["now"]),
        attempts=1,
        backoff_initial=0,
    )
    providers["groq"].fail_with = ProviderError("500", provider="groq", retryable=False, status=500)
    providers["groq"].fail_times = -1
    for _ in range(2):
        await gw.complete("small", MSG)
    calls = len(providers["groq"].calls)
    small = gw.breaker_for(cfg.models.models["small"])
    assert await small.state() == "open"
    await gw.complete("small", MSG)
    assert len(providers["groq"].calls) == calls  # open circuit: the small model not called
    t["now"] = 31
    assert await small.state() == "half_open"


@pytest.mark.parametrize(
    "error",
    [
        ProviderError("openrouter: refusal", provider="groq", retryable=False),
        ProviderError("HTTP 400 image too large", provider="groq", retryable=False, status=400),
    ],
)
async def test_refusals_and_bad_requests_do_not_open_the_breaker(cfg, providers, error):
    gw = Gateway(cfg, providers, attempts=1, backoff_initial=0)
    providers["groq"].fail_with = error
    providers["groq"].fail_times = -1
    for _ in range(5):
        await gw.complete("small", MSG)  # answered by the fallback tier each time
    assert await gw.breaker_for(cfg.models.models["small"]).state() == "closed"


async def test_one_models_outage_does_not_open_another_models_breaker(cfg, providers):
    gw = Gateway(cfg, providers, attempts=1, backoff_initial=0)
    small_id = cfg.models.models["small"].id
    real = providers["groq"].complete

    async def flaky(model, messages, **kw):
        if model.id == small_id:
            raise ProviderError("503", provider="groq", retryable=False, status=503)
        return await real(model, messages, **kw)

    providers["groq"].complete = flaky
    for _ in range(5):
        await gw.complete("small", MSG)
    assert await gw.breaker_for(cfg.models.models["small"]).state() == "open"
    assert await gw.breaker_for(cfg.models.models["large"]).state() == "closed"
    c = await gw.complete("large", MSG)  # same provider, different model: still served
    assert c.model == cfg.models.models["large"].id


async def test_half_open_lets_exactly_one_probe_through():
    t = {"now": 0.0}
    b = MemoryBreaker(1, 30, clock=lambda: t["now"])
    await b.record_failure()
    assert not await b.allow()
    t["now"] = 31
    assert await b.allow()  # the probe
    assert not await b.allow()  # everyone else waits for its result
    assert await b.state() == "half_open"  # reading the state does not claim the probe
    await b.record_success()
    assert await b.allow() and await b.state() == "closed"


async def test_redis_breaker_shares_one_probe_across_replicas():
    fakeredis = pytest.importorskip("fakeredis")
    from neuroroute.providers.breaker import RedisBreaker

    r = fakeredis.FakeAsyncRedis()
    a, b = RedisBreaker(r, "m", 1, 0.05), RedisBreaker(r, "m", 1, 0.05)
    await a.record_failure()
    assert not await a.allow() and not await b.allow()
    import asyncio

    await asyncio.sleep(0.06)
    assert [await a.allow(), await b.allow()].count(True) == 1


async def test_chaos_block(cfg, providers):
    gw = Gateway(cfg, providers, blocked_tiers={"large"})
    trace = Trace("q", "auto")
    c = await gw.complete("large", MSG, trace=trace)
    assert c.provider == "openrouter" and not providers["groq"].calls
    assert trace.steps[0].detail["reason"] == "blocked (chaos test)"


async def test_all_fail_raises(cfg, providers):
    for p in providers.values():
        p.fail_with = ProviderError("x", provider=p.name, retryable=False)
        p.fail_times = -1
    gw = Gateway(cfg, providers, attempts=1)
    with pytest.raises(AllProvidersFailed):
        await gw.complete("small", MSG)


async def test_replay_makes_reruns_free(cfg, providers, tmp_path):
    replay = ReplayCache(tmp_path / "r.sqlite")
    gw = Gateway(cfg, providers, replay=replay)
    a = await gw.complete("small", MSG, temperature=0.0)
    b = await gw.complete("small", MSG, temperature=0.0)
    assert len(providers["groq"].calls) == 1
    assert b.replayed and b.text == a.text and b.latency_ms == a.latency_ms
    await gw.complete("small", MSG, temperature=0.0, sample_idx=1)
    assert len(providers["groq"].calls) == 2


async def test_an_openrouter_outage_is_served_by_the_same_model_on_groq(providers):
    """Live config: small and large go through OpenRouter; when it is down, the same model on
    Groq's own API answers, before any other model family."""
    from neuroroute.config import load_config
    from tests.conftest import ROOT

    live = load_config(ROOT / "config")
    providers["openrouter"].fail_with = ProviderError(
        "502", provider="openrouter", retryable=False, status=502
    )
    providers["openrouter"].fail_times = -1
    gw = Gateway(live, providers, attempts=1, backoff_initial=0)
    for tier in ("small", "large"):
        trace = Trace("q", "auto")
        c = await gw.complete(tier, MSG, trace=trace)
        assert c.provider == "groq" and c.model == live.models.models[tier].id
        assert [s.kind for s in trace.steps] == ["fallback", "route"]
        assert trace.steps[-1].detail == {"tier": f"{tier}_direct", "fallback_from": tier}


async def test_a_fallback_on_an_endpoint_already_tried_is_skipped(cfg, providers):
    """Test config: small is already Groq direct, so small_direct is the same endpoint and the
    chain goes on to another model family."""
    providers["groq"].fail_with = ProviderError("down", provider="groq", retryable=False)
    providers["groq"].fail_times = -1
    trace = Trace("q", "auto")
    c = await Gateway(cfg, providers, attempts=1).complete("small", MSG, trace=trace)
    assert c.provider == "openrouter"
    assert len(providers["groq"].calls) == 1  # small tried once, small_direct skipped


def test_a_single_fallback_name_is_a_one_item_chain():
    from neuroroute.config import ModelsFile

    m = {"provider": "groq", "id": "x", "price_in": 0.1, "price_out": 0.1}
    f = ModelsFile(
        models={"small": m, "large": m, "top": m, "verifier": m},
        fallbacks={"small": "top", "large": ["top", "small"]},
    )
    assert f.fallbacks == {"small": ["top"], "large": ["top", "small"]}
