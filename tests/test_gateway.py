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
    breakers = {n: MemoryBreaker(2, 30, clock=lambda: t["now"]) for n in providers}
    gw = Gateway(cfg, providers, breakers, attempts=1, backoff_initial=0)
    providers["groq"].fail_with = ProviderError("500", provider="groq", retryable=False)
    providers["groq"].fail_times = -1
    for _ in range(2):
        await gw.complete("small", MSG)
    calls = len(providers["groq"].calls)
    assert await breakers["groq"].state() == "open"
    await gw.complete("small", MSG)
    assert len(providers["groq"].calls) == calls  # open circuit: Groq not called
    t["now"] = 31
    assert await breakers["groq"].state() == "half_open"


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
