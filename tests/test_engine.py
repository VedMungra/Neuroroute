import itertools

import numpy as np
import pytest

from neuroroute.confidence import Calibrator, parse_probability, raw_score
from neuroroute.engine import BadRequest
from tests.conftest import make_engine


async def test_confident_small_answer_returns_without_escalation(cfg, gateway, providers):
    eng = make_engine(cfg, gateway)
    res = await eng.answer("What is the capital of France?", "auto")
    assert res.route == "small" and res.final_route == "small"
    assert res.escalations == 0 and not res.low_confidence
    assert not res.used_large
    assert [s["kind"] for s in res.steps].count("sample") == 2  # 3 samples, first is "route"
    assert not providers["openrouter"].calls  # agreement 1.0 + p 0.9: no verifier needed


async def test_disagreement_escalates_up_the_ladder(cfg, gateway, providers):
    counter = itertools.count()
    # small model disagrees with itself; large model is consistent
    providers["groq"].script = lambda m, msgs, s, t: (
        f"Answer: {next(counter)}" if m.id == "openai/gpt-oss-20b" else "Answer: Paris"
    )
    providers["openrouter"].script = lambda m, msgs, s, t: "0.95"  # verifier
    eng = make_engine(cfg, gateway, probs=dict.fromkeys(cfg.route_names, 0.6) | {"small": 0.7})
    res = await eng.answer("Hard question?", "auto")
    assert res.route == "small"
    assert res.escalations >= 1
    assert res.final_route == "large"
    assert res.answer == "Paris"
    assert res.used_large
    assert any(s["kind"] == "escalate" for s in res.steps)
    assert any(s["kind"] == "verify" for s in res.steps)


async def test_budget_stops_escalation(cfg, gateway, providers):
    counter = itertools.count()
    providers["groq"].script = lambda m, msgs, s, t: f"Answer: {next(counter)}"
    providers["openrouter"].script = lambda m, msgs, s, t: "0.1"
    cfg.budgets.per_request.max_usd = 0.0000001
    eng = make_engine(cfg, gateway, probs=dict.fromkeys(cfg.route_names, 0.6) | {"small": 0.7})
    res = await eng.answer("Hard question?", "auto")
    assert res.escalations == 0
    assert res.low_confidence
    assert any(s["kind"] == "budget" for s in res.steps)
    assert "cost cap" in res.reason


async def test_fixed_and_forced_modes(cfg, gateway, providers):
    eng = make_engine(cfg, gateway)
    res = await eng.answer("q", "fixed")
    assert res.route == "large_rag" and res.confidence is None
    assert any(s["name"] == "retrieval" for s in res.steps)
    res = await eng.answer("2+2?", "small_math")
    assert res.route == "small_math"
    with pytest.raises(BadRequest):
        await eng.answer("q", "nonsense")


async def test_math_route_uses_calculator(cfg, gateway, providers):
    providers["groq"].script = lambda m, msgs, s, t: "<expr>(48 + 48*3) * 2.5</expr>\nAnswer: 470"
    eng = make_engine(cfg, gateway)
    res = await eng.answer("muffins?", "small_math")
    assert res.answer == "480"  # the calculator overrides the model's arithmetic slip
    calc = [s for s in res.steps if s["name"] == "calculator"]
    assert calc and calc[0]["detail"]["value"] == "480"


async def test_audio_is_transcribed_then_routed(cfg, gateway):
    eng = make_engine(cfg, gateway)
    res = await eng.answer(None, "auto", audio=b"fake-bytes")
    assert res.transcript == "what is the capital of france"
    assert res.steps[0]["kind"] == "transcribe"


async def test_no_escalation_mode(cfg, gateway, providers):
    eng = make_engine(cfg, gateway, escalate=False)
    res = await eng.answer("q", "auto")
    assert res.confidence is None and res.escalations == 0
    assert len(providers["groq"].calls) == 1


def test_raw_score_and_probability(cfg):
    c = cfg.routing.confidence
    assert raw_score(c, 1.0, None, None) == 1.0
    assert raw_score(c, None, None, None) == 0.5
    assert 0 < raw_score(c, 0.33, 0.9, 0.7) < 1
    assert parse_probability("0.85") == 0.85
    assert parse_probability("I'd say 0.3.") == 0.3
    assert parse_probability("1") == 1.0
    assert parse_probability("maybe") is None


def test_isotonic_calibrator_is_monotonic():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 500)
    y = (rng.uniform(0, 1, 500) < raw**2).astype(float)  # overconfident raw scores
    cal = Calibrator().fit(raw, y)
    vals = [cal(x) for x in np.linspace(0, 1, 11)]
    assert all(a <= b + 1e-9 for a, b in itertools.pairwise(vals))
    assert cal(0.5) < 0.5


async def test_confident_router_skips_checks(cfg, gateway, providers):
    cfg.routing.confidence.skip_above = 0.90
    probs = dict.fromkeys(cfg.route_names, 0.5) | {"small": 0.95}
    res = await make_engine(cfg, gateway, probs=probs).answer("Capital of France?", "auto")
    assert res.route == res.final_route == "small"
    assert len(providers["groq"].calls) == 1  # one answer: no extra samples
    assert not providers["openrouter"].calls  # no verifier, no escalation
    assert res.escalations == 0 and not res.low_confidence
    assert res.confidence == 0.95 and "checks skipped" in res.reason
    conf = [s for s in res.steps if s["kind"] == "confidence"]
    assert conf[0]["detail"]["skipped"] is True


async def test_router_below_skip_threshold_still_checks(cfg, gateway, providers):
    cfg.routing.confidence.skip_above = 0.90
    probs = dict.fromkeys(cfg.route_names, 0.5) | {"small": 0.88}
    res = await make_engine(cfg, gateway, probs=probs).answer("Capital of France?", "auto")
    assert res.route == "small"
    assert [s["kind"] for s in res.steps].count("sample") == 2  # full 3-sample check
    assert "checks skipped" not in res.reason


def test_shipped_config_checks_only_when_no_route_reaches_tau():
    from neuroroute.config import load_config
    from tests.conftest import ROOT

    r = load_config(ROOT / "config").routing
    assert r.confidence.skip_above == r.router.tau  # set together by `neuroroute-eval cv`


async def test_daily_cap_blocks_paid_requests_but_serves_cached_ones(cfg, gateway):
    from neuroroute.budget import MemoryDailySpend
    from neuroroute.cache import MemoryCache
    from neuroroute.engine import RateLimited

    daily = MemoryDailySpend()
    eng = make_engine(cfg, gateway, cache=MemoryCache(), daily=daily, daily_max_usd=1e-9)
    res = await eng.answer("What is the capital of France?", "auto")
    assert res.cost_usd > 0
    assert await daily.spent() == pytest.approx(res.cost_usd)
    again = await eng.answer("What is the capital of France?", "auto")
    assert again.cached and again.cost_usd == 0
    with pytest.raises(RateLimited, match="daily budget"):
        await eng.answer("Who wrote Hamlet?", "auto")


async def test_no_daily_cap_by_default(cfg, gateway):
    eng = make_engine(cfg, gateway)
    for _ in range(3):
        await eng.answer("Who wrote Hamlet?", "auto")
