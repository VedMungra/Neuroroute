"""Serving profiles: "fast" (the tiers as written) and "economy" (the same models on a cheaper,
slower endpoint). In these tests the fast small and large tiers are on Groq and the economy
ones on OpenRouter, so the provider a call reaches shows which profile served it."""

import pytest

from neuroroute.cache import MemoryCache
from neuroroute.config import DEFAULT_PROFILE, ModelConfig, ModelsFile
from neuroroute.engine import BadRequest
from neuroroute.providers.base import ProviderError
from neuroroute.providers.gateway import PROFILE, Gateway
from tests.conftest import make_engine


def model_steps(res):
    return [s for s in res.steps if s["kind"] in ("route", "sample") and s.get("model")]


async def test_fast_is_the_default_and_unchanged(cfg, gateway, providers):
    res = await make_engine(cfg, gateway).answer("What is the capital of France?", "auto")
    assert res.profile == DEFAULT_PROFILE
    assert len(providers["groq"].calls) == 3 and not providers["openrouter"].calls
    assert all("profile" not in s["detail"] for s in res.steps)


async def test_economy_serves_the_same_route_from_the_cheaper_endpoint(cfg, gateway, providers):
    res = await make_engine(cfg, gateway).answer(
        "What is the capital of France?", "auto", profile="economy"
    )
    assert res.profile == "economy"
    assert res.route == "small" and res.final_route == "small"  # routing is unchanged
    assert not providers["groq"].calls
    assert [c["model"] for c in providers["openrouter"].calls] == ["openai/gpt-oss-20b"] * 3
    economy = cfg.models.models["small_economy"]
    for s in model_steps(res):
        assert s["detail"]["tier"] == "small"  # the tier the plan asked for
        assert s["detail"]["profile"] == "economy"
        assert s["detail"]["upstream"] == "deepinfra/bf16"
        assert s["cost_usd"] == pytest.approx(economy.cost(100, 20))
    decision = next(s for s in res.steps if s["kind"] == "route" and s["name"] == "decision")
    assert decision["detail"]["profile"] == "economy"
    assert PROFILE.get() == DEFAULT_PROFILE  # nothing leaks into the next request


async def test_economy_fixed_pipeline_uses_the_economy_large_model(cfg, gateway, providers):
    res = await make_engine(cfg, gateway).answer("q", "fixed", profile="economy")
    assert res.route == "large_rag" and res.used_large
    assert [c["model"] for c in providers["openrouter"].calls] == ["openai/gpt-oss-120b"]
    assert not providers["groq"].calls


async def test_profiles_have_their_own_cache_entries(cfg, gateway, providers):
    eng = make_engine(cfg, gateway)
    eng.cache = MemoryCache()
    q = "What is the capital of France?"
    assert not (await eng.answer(q, "auto")).cached
    economy = await eng.answer(q, "auto", profile="economy")
    assert not economy.cached and providers["openrouter"].calls  # not the fast answer
    again = await eng.answer(q, "auto", profile="economy")
    assert again.cached and again.profile == "economy"
    assert (await eng.answer(q, "auto")).cached


async def test_unknown_profile_is_refused_before_any_call(cfg, gateway, providers):
    with pytest.raises(BadRequest, match="profile must be one of"):
        await make_engine(cfg, gateway).answer("q", "auto", profile="turbo")
    assert not any(p.calls for p in providers.values())


async def test_economy_falls_back_when_its_endpoint_is_down(cfg, gateway, providers):
    def script(m, msgs, system, t):
        if m.id == "openai/gpt-oss-20b":
            raise ProviderError(
                "deepinfra down", provider="openrouter", retryable=False, status=503
            )
        return "Answer: Paris"

    providers["openrouter"].script = script
    providers["groq"].script = lambda m, msgs, system, t: "Answer: Paris"
    res = await make_engine(cfg, gateway).answer("Capital of France?", "auto", profile="economy")
    assert res.answer == "Paris" and res.fallback
    assert any(s["kind"] == "fallback" for s in res.steps)
    # The same model on Groq's own API answered first, before another model family.
    served = [s for s in res.steps if s["detail"].get("fallback_from") == "small"]
    assert served and served[0]["provider"] == "groq"


def test_one_breaker_per_served_endpoint():
    pinned = {"provider": {"order": ["groq"], "allow_fallbacks": False}}
    groq = ModelConfig(provider="openrouter", id="m", price_in=0, price_out=0, extra=pinned)
    deep = groq.model_copy(update={"extra": {"provider": {"order": ["deepinfra/bf16"]}}})
    plain = groq.model_copy(update={"extra": {}})
    keys = {Gateway.breaker_key(m) for m in (groq, deep, plain)}
    assert keys == {"openrouter:m@groq", "openrouter:m@deepinfra/bf16", "openrouter:m"}


def test_profiles_must_name_known_tiers(cfg):
    base = cfg.models.model_dump()
    with pytest.raises(ValueError, match="unknown tier"):
        ModelsFile(**{**base, "profiles": {"economy": {"small": "nowhere"}}})
    with pytest.raises(ValueError, match="do not map it"):
        ModelsFile(**{**base, "profiles": {DEFAULT_PROFILE: {"small": "small_economy"}}})
    assert cfg.models.profile_names == ["fast", "economy"]


def test_api_accepts_a_profile_and_reports_it(api):
    body = api.post("/v1/answer", json={"query": "Capital of France?", "profile": "economy"}).json()
    assert body["profile"] == "economy"
    assert api.post("/v1/answer", json={"query": "Capital of Italy?"}).json()["profile"] == "fast"
    r = api.post("/v1/answer", json={"query": "q", "profile": "turbo"})
    assert r.status_code == 400 and "profile must be one of" in r.json()["detail"]
    assert api.get("/v1/config").json()["profiles"] == ["fast", "economy"]


def test_multipart_requests_carry_the_profile_too(api):
    r = api.post(
        "/v1/answer",
        files={"audio": ("q.webm", b"fake-audio", "audio/webm")},
        data={"profile": "economy"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["profile"] == "economy"
