import itertools

import numpy as np
import pytest

from neuroroute.confidence import Calibrator, parse_probability, raw_score
from neuroroute.engine import BadRequest
from tests.conftest import FakeWeb, make_engine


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


# -- matching the SNH-AI-02 stages: complexity, plan, answer check, fees, deadline ----------


async def test_complexity_and_plan_come_from_the_router_estimate(cfg, gateway):
    tau = cfg.routing.router.tau
    cases = [
        (dict.fromkeys(cfg.route_names, 0.9), "small", "easy"),
        (dict.fromkeys(cfg.route_names, 0.5) | {"small_rag": 0.9}, "small_rag", "moderate"),
        (dict.fromkeys(cfg.route_names, 0.5) | {"large": 0.9}, "large", "moderate"),
        (dict.fromkeys(cfg.route_names, tau - 0.1), "small", "high-risk"),
    ]
    for probs, route, complexity in cases:
        res = await make_engine(cfg, gateway, probs=probs).answer("Who wrote Hamlet?", "auto")
        assert (res.route, res.complexity) == (route, complexity)
        assert res.plan[0] == route and len(res.plan) >= 2  # rung 0, then the ladder
        decision = res.steps[0]
        assert decision["detail"]["complexity"] == complexity
        assert decision["detail"]["plan"] == res.plan
    res = await make_engine(cfg, gateway).answer("Who wrote Hamlet?", "fixed")
    assert res.complexity is None and res.plan == ["large_rag"]


async def test_fast_path_answer_check_passes_a_real_answer(cfg, gateway, providers):
    cfg.routing.confidence.skip_above = 0.80
    res = await make_engine(cfg, gateway).answer("Capital of France?", "auto")
    assert res.escalations == 0 and "answer check passed" in res.reason
    conf = [s for s in res.steps if s["kind"] == "confidence"]
    assert conf[0]["detail"]["answer_check"] == "ok"
    assert len(providers["groq"].calls) == 1


async def test_fast_path_non_answer_escalates_instead_of_returning(cfg, gateway, providers):
    cfg.routing.confidence.skip_above = 0.80
    providers["groq"].script = lambda m, msgs, s, t: (
        "Answer: Unknown." if m.id == "openai/gpt-oss-20b" else "Answer: Paris"
    )
    providers["openrouter"].script = lambda m, msgs, s, t: "0.95"  # verifier on rung 1
    res = await make_engine(cfg, gateway).answer("Capital of France?", "auto")
    assert res.route == "small" and res.final_route == "large"
    assert res.answer == "Paris" and res.escalations == 1 and not res.low_confidence
    assert "answer check failed (the model did not answer)" in res.reason
    esc = [s for s in res.steps if s["kind"] == "escalate"]
    assert esc[0]["detail"]["reason"] == "answer check failed: the model did not answer"
    assert not any(s["kind"] == "sample" for s in res.steps)  # rung 0 was not re-run


async def test_web_search_runs_once_per_request_and_escalations_reuse_it(cfg, gateway, providers):
    counter = itertools.count()
    providers["groq"].script = lambda m, msgs, s, t: (
        f"Answer: {next(counter)}" if m.id == "openai/gpt-oss-20b" else "Answer: Paris"
    )
    providers["openrouter"].script = lambda m, msgs, s, t: "0.1"  # verifier and top: unsure
    fee = cfg.routing.web.usd_per_search
    assert fee > 0
    probs = dict.fromkeys(cfg.route_names, 0.5) | {"small_web": 0.7}
    web_tool = FakeWeb()
    eng = make_engine(cfg, gateway, probs=probs)
    eng.executor.web = web_tool
    res = await eng.answer("Latest champion?", "auto")
    web = [s for s in res.steps if s["name"] == "web_search"]
    assert len(web) == 3  # small_web, large_web, top with rag + web
    assert len(web_tool.calls) == 1  # one search; the two escalation rungs reuse its results
    assert web[0]["detail"]["searches"] == 1 and web[0]["cost_usd"] == fee
    assert all(s["detail"]["reused"] and s["cost_usd"] == 0 for s in web[1:])
    assert res.escalations == 2 and not any(s["kind"] == "budget" for s in res.steps)
    assert res.cost_usd >= fee  # the tracked cost includes the one fee


async def test_benchmark_executor_counts_model_tokens_only(cfg, gateway):
    from neuroroute.confidence import ConfidenceScorer
    from neuroroute.engine import Engine
    from neuroroute.routes import Executor
    from tests.conftest import FakeRetriever, FakeWeb, FixedRouter

    ex = Executor(cfg, gateway, FakeRetriever(), FakeWeb(), search_fee_usd=0.0)
    scorer = ConfidenceScorer(cfg.routing.confidence, gateway, Calibrator(None))
    eng = Engine(cfg, ex, scorer, FixedRouter(dict.fromkeys(cfg.route_names, 0.9)))
    res = await eng.answer("Latest champion?", "small_web")
    web = [s for s in res.steps if s["name"] == "web_search"]
    assert web[0]["detail"]["searches"] == 1 and web[0]["cost_usd"] == 0.0


async def test_latency_cap_cuts_a_running_escalation(cfg, gateway, providers):
    import asyncio
    import time

    counter = itertools.count()
    providers["groq"].script = lambda m, msgs, s, t: f"Answer: {next(counter)}"
    providers["openrouter"].script = lambda m, msgs, s, t: "0.1"
    fast = providers["groq"].complete

    async def slow_large(model, messages, **kw):
        if model.id == cfg.models.models["large"].id:
            await asyncio.sleep(5)
        return await fast(model, messages, **kw)

    providers["groq"].complete = slow_large
    cfg.budgets.per_request.max_ms = 300
    eng = make_engine(cfg, gateway, probs=dict.fromkeys(cfg.route_names, 0.5) | {"small": 0.7})
    t0 = time.perf_counter()
    res = await eng.answer("Hard question?", "auto")
    assert time.perf_counter() - t0 < 2.0  # not the 5 s the large model would take
    assert res.final_route == "small" and res.low_confidence and res.escalations == 1
    stop = [s for s in res.steps if s["kind"] == "budget"]
    assert stop and "latency cap: 300 ms reached during rung 1" in stop[0]["detail"]["reason"]
    assert "latency cap" in res.reason


async def test_a_silent_recording_is_not_answered(cfg, gateway, providers):
    async def silence(audio, filename, cfg_):
        return "Thank you. Thank you.", 0.0001

    providers["groq"].transcribe = silence
    eng = make_engine(cfg, gateway)
    with pytest.raises(BadRequest, match="No question heard"):
        await eng.answer(None, "auto", audio=b"fake-bytes")
    assert not any("messages" in c for c in providers["groq"].calls)  # no model was asked


def test_daily_cap_message_shows_amounts_under_a_cent():
    from neuroroute.engine import _money

    assert _money(0.5) == "$0.50"
    assert _money(0.0005) == "$0.0005"
    assert _money(0.00025) == "$0.00025"


async def test_one_visitor_cannot_use_up_the_rate_limit(cfg, gateway):
    from neuroroute.budget import MemoryTokenBucket
    from neuroroute.engine import RateLimited

    eng = make_engine(cfg, gateway, client_bucket=MemoryTokenBucket(2, 0.0001))
    await eng.answer("q1", "auto", client="1.1.1.1")
    await eng.answer("q2", "auto", client="1.1.1.1")
    with pytest.raises(RateLimited, match="too quickly"):
        await eng.answer("q3", "auto", client="1.1.1.1")
    assert (await eng.answer("q4", "auto", client="2.2.2.2")).answer  # someone else still can


async def test_per_visitor_daily_allowance(cfg, gateway):
    from neuroroute.budget import MemoryDailySpend
    from neuroroute.cache import MemoryCache
    from neuroroute.engine import RateLimited

    eng = make_engine(
        cfg,
        gateway,
        cache=MemoryCache(),
        daily=MemoryDailySpend(),
        daily_max_usd=1.0,
        daily_per_client_usd=1e-9,
    )
    await eng.answer("Who wrote Hamlet?", "auto", client="1.1.1.1")  # spends past 1e-9
    with pytest.raises(RateLimited, match="your daily allowance"):
        await eng.answer("Who wrote Macbeth?", "auto", client="1.1.1.1")
    assert (await eng.answer("Who wrote Hamlet?", "auto", client="1.1.1.1")).cached
    assert (await eng.answer("Who wrote Macbeth?", "auto", client="2.2.2.2")).answer


class _QuotaGone:
    """Web search with its quota used up: every call is refused with Tavily's 432 (plan usage
    limit), and, like the real client, a refused call is not counted as a billed search."""

    def __init__(self):
        self.calls = 0

    async def search(self, query, max_results=4, recent_window=None, on_call=None):
        import httpx

        self.calls += 1
        req = httpx.Request("POST", "https://api.tavily.com/search")
        raise httpx.HTTPStatusError(
            "Client error '432 ' plan usage limit exceeded",
            request=req,
            response=httpx.Response(432, request=req),
        )


def _engine_with_web(cfg, gateway, web, probs):
    from neuroroute.confidence import ConfidenceScorer
    from neuroroute.engine import Engine
    from neuroroute.routes import Executor
    from tests.conftest import FakeRetriever, FixedRouter

    ex = Executor(cfg, gateway, FakeRetriever(), web)
    scorer = ConfidenceScorer(cfg.routing.confidence, gateway, Calibrator(None))
    return Engine(cfg, ex, scorer, FixedRouter(probs))


async def test_failed_web_search_is_not_a_silent_success(cfg, gateway, providers):
    """The fast path used to return the small model's context-free guess as if the search
    had worked. Now the failed search counts as a failed check: it escalates, and the answer
    comes back flagged and explained."""
    cfg.routing.confidence.skip_above = 0.80
    providers["groq"].script = lambda m, msgs, s, t: "Answer: Somebody"
    providers["openrouter"].script = lambda m, msgs, s, t: "0.95"
    web = _QuotaGone()
    probs = dict.fromkeys(cfg.route_names, 0.1) | {"small_web": 0.9}
    res = await _engine_with_web(cfg, gateway, web, probs).answer("Who won yesterday?", "auto")
    assert res.route == "small_web" and res.escalations >= 1
    esc = [s for s in res.steps if s["kind"] == "escalate"]
    assert esc[0]["detail"]["reason"] == "answer check failed: web search failed"
    assert res.low_confidence  # every rung lost its web results
    assert "web search failed, so this answer had no such context" in res.reason
    search = [s for s in res.steps if s["name"] == "web_search"]
    assert all("432" in s["detail"]["error"] for s in search)
    # Refused once, then skipped on every later rung: one request to the search API, no fees.
    assert web.calls == 1
    assert search[0]["detail"]["refused"] == 432
    assert all(s["detail"].get("skipped") for s in search[1:]) and len(search) >= 2
    assert all(s["cost_usd"] == 0 for s in search)


async def test_answer_without_its_context_is_never_accepted_outright(cfg, gateway, providers):
    """Full check path: the samples agree and the verifier is sure, but the search failed, so
    the engine climbs instead of accepting; a rung that had its context would win."""
    providers["groq"].script = lambda m, msgs, s, t: "Answer: Somebody"
    providers["openrouter"].script = lambda m, msgs, s, t: "0.99"
    probs = dict.fromkeys(cfg.route_names, 0.1) | {"small_web": 0.7}
    res = await _engine_with_web(cfg, gateway, _QuotaGone(), probs).answer(
        "Who won the latest final?", "auto"
    )
    conf = [s for s in res.steps if s["kind"] == "confidence"]
    assert conf and all(s["detail"]["tool_problem"] == "web search failed" for s in conf)
    assert res.escalations == len(conf) - 1 >= 1  # climbed past rung 0
    assert res.low_confidence


async def test_flagged_answers_are_not_cached(cfg, gateway, providers):
    from neuroroute.cache import MemoryCache

    cfg.routing.confidence.skip_above = 0.80
    providers["groq"].script = lambda m, msgs, s, t: "Answer: Somebody"
    providers["openrouter"].script = lambda m, msgs, s, t: "0.95"
    probs = dict.fromkeys(cfg.route_names, 0.1) | {"small_web": 0.9}
    eng = _engine_with_web(cfg, gateway, _QuotaGone(), probs)
    eng.cache = MemoryCache()
    await eng.answer("Who won yesterday?", "auto")
    res = await eng.answer("Who won yesterday?", "auto")
    assert not res.cached
