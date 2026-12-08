"""The accuracy dial: a request picks a named confidence bar instead of tau."""

from __future__ import annotations

import pytest

from neuroroute.cache import MemoryCache
from neuroroute.engine import BadRequest
from tests.conftest import make_engine

# small clears the cheapest bar only, large the balanced one, large_rag the careful one.
PROBS = {
    "small": 0.65,
    "small_math": 0.0,
    "small_rag": 0.0,
    "small_web": 0.0,
    "large": 0.85,
    "large_rag": 0.95,
}


def decision(res) -> dict:
    return next(s for s in res.steps if s["kind"] == "route")["detail"]


@pytest.mark.parametrize(
    ("level", "route", "tau"),
    [("cheapest", "small", 0.60), ("balanced", "large", 0.80), ("careful", "large_rag", 0.90)],
)
async def test_each_level_routes_on_its_own_bar(cfg, gateway, level, route, tau):
    eng = make_engine(cfg, gateway, probs=PROBS)
    res = await eng.answer("Who painted the Night Watch?", "auto", accuracy=level)
    assert res.accuracy == level and res.route == route
    assert decision(res)["tau"] == pytest.approx(tau)


async def test_no_level_means_tau(cfg, gateway):
    eng = make_engine(cfg, gateway, probs=PROBS)
    res = await eng.answer("Who painted the Night Watch?", "auto")
    assert res.accuracy == cfg.routing.router.default_level and res.route == "large"
    assert "accuracy" not in decision(res)  # the default level is not repeated in the trace


async def test_an_unknown_level_is_refused(cfg, gateway):
    eng = make_engine(cfg, gateway, probs=PROBS)
    with pytest.raises(BadRequest, match="accuracy must be one of"):
        await eng.answer("Who painted the Night Watch?", "auto", accuracy="perfect")


async def test_each_level_has_its_own_cache_entries_and_wrong_answers_leave_them_all(cfg, gateway):
    eng = make_engine(cfg, gateway, probs=PROBS, cache=MemoryCache())
    q = "Who painted the Night Watch?"
    cheap = await eng.answer(q, "auto", accuracy="cheapest")
    again = await eng.answer(q, "auto", accuracy="cheapest")
    other = await eng.answer(q, "auto", accuracy="careful")
    assert not cheap.cached and again.cached and again.route == "small"
    assert not other.cached and other.route == "large_rag"  # not the cheapest level's answer
    assert await eng.forget(q, "auto")
    assert not (await eng.answer(q, "auto", accuracy="cheapest")).cached
    assert not (await eng.answer(q, "auto", accuracy="careful")).cached


def test_the_api_takes_the_level_and_lists_them(api):
    levels = api.get("/v1/config").json()["levels"]
    assert set(levels) == {"cheapest", "balanced", "careful"}
    r = api.post(
        "/v1/answer", json={"query": "Who painted the Night Watch?", "accuracy": "careful"}
    )
    assert r.status_code == 200 and r.json()["accuracy"] == "careful"
    bad = api.post("/v1/answer", json={"query": "Who painted the Night Watch?", "accuracy": "x"})
    assert bad.status_code == 400


def test_the_openai_endpoint_takes_the_level_as_an_extra_field(api):
    r = api.post(
        "/v1/chat/completions",
        json={
            "model": "neuroroute",
            "messages": [{"role": "user", "content": "Who painted the Night Watch?"}],
            "accuracy": "cheapest",
        },
    )
    assert r.status_code == 200 and r.json()["neuroroute"]["accuracy"] == "cheapest"


@pytest.mark.parametrize(
    ("level", "skipped"), [("cheapest", True), ("balanced", True), ("careful", False)]
)
async def test_the_full_check_is_only_skipped_above_the_requests_own_bar(
    cfg, gateway, level, skipped
):
    cfg.routing.confidence.skip_above = 0.80  # as live
    probs = dict.fromkeys(cfg.route_names, 0.0) | {"large_rag": 0.86}
    eng = make_engine(cfg, gateway, probs=probs)
    res = await eng.answer("Who painted the Night Watch?", "auto", accuracy=level)
    conf = next(s for s in res.steps if s["kind"] == "confidence")
    assert bool(conf["detail"].get("skipped")) is skipped
