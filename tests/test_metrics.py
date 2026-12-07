"""Dashboard metrics: Cost saved compares like with like, and search fees are shown apart."""

import asyncio

import pytest

from neuroroute.db.models import StepRow, TraceRow
from neuroroute.db.store import TraceStore
from tests.conftest import make_engine

BASE = {"fast": 0.00038, "economy": 0.00004}


def _row(i, cost=0.0, *, mode="auto", kind="text", cached=False, status="ok", ms=1000.0, steps=()):
    r = TraceRow(
        id=f"t{i:02d}",
        query=f"q{i}",
        input_kind=kind,
        mode=mode,
        cached=cached,
        status=status,
        cost_usd=cost,
        baseline_cost_usd=0.000888,  # the old, inflated estimate saved with each trace
        latency_ms=ms,
    )
    r.steps = [
        StepRow(idx=j, kind=k, name=k, cost_usd=c, detail=d or {}, provider=p)
        for j, (k, c, d, p) in enumerate(steps)
    ]
    return r


def _model(c, profile=None):
    return ("route", c, {"profile": profile} if profile else {}, "openrouter")


@pytest.fixture
def store(tmp_path):
    pytest.importorskip("aiosqlite")
    s = TraceStore(f"sqlite+aiosqlite:///{tmp_path / 'm.db'}")
    asyncio.run(s.init())
    yield s
    asyncio.run(s.engine.dispose())


def _metrics(store, rows, baseline=BASE):
    async def go():
        for r in rows:
            await store.save(r)
        return await store.metrics(baseline_usd=baseline)

    return asyncio.run(go())


def test_cost_saved_is_model_cost_on_routed_text_questions_against_the_same_profile(store):
    rows = [
        _row(1, 0.0001, steps=[_model(0.0001)]),
        # News: a $0.008 search would otherwise swamp the comparison (it showed -101%).
        _row(2, 0.0083, ms=4000, steps=[("tool", 0.008, {"searches": 1}, None), _model(0.0003)]),
        _row(3, 0.0, cached=True, steps=[("cache", 0.0, None, None)]),
        _row(4, 0.00007, kind="image", steps=[_model(0.00007)]),
        _row(5, 0.0004, mode="fixed", steps=[_model(0.0004)]),
        _row(6, 0.00002, steps=[_model(0.00002, "economy")]),
        # Voice: both pipelines would pay for transcription, so it is left out of both.
        _row(7, 0.0002, kind="audio", steps=[("transcribe", 0.0001, None, "groq"), _model(0.0001)]),
        _row(8, 0.0, status="error", steps=[("fallback", 0.0, None, "groq")]),
    ]
    m = _metrics(store, rows)
    assert m["requests"] == 8 and m["answered"] == 7 and m["errors"] == 1
    assert m["compared"] == 4  # rows 1, 2, 6, 7
    assert m["model_cost_usd"] == pytest.approx(0.00052)
    assert m["baseline_cost_usd"] == pytest.approx(3 * 0.00038 + 0.00004)
    assert m["cost_saved_pct"] == pytest.approx(55.9, abs=0.05)
    assert m["search_fees_usd"] == pytest.approx(0.008) and m["searches"] == 1
    assert m["cost_usd"] == pytest.approx(sum(r.cost_usd for r in rows))
    # Fallbacks come from the same window as everything else.
    assert m["fallbacks_by_provider"] == {"groq": 1}


def test_no_routed_questions_means_no_saving_claimed(store):
    m = _metrics(store, [_row(1, 0.0, cached=True), _row(2, 0.0004, mode="fixed")])
    assert m["compared"] == 0
    assert m["cost_saved_pct"] is None and m["cost_saved_usd"] is None


def test_slow_case_time_is_an_observed_time_not_an_interpolated_one(store):
    times = [1100.0, 1400.0, 1430.0, 3900.0, 12170.0]
    m = _metrics(
        store, [_row(i, 0.0001, ms=t, steps=[_model(0.0001)]) for i, t in enumerate(times)]
    )
    assert m["max_ms"] == 12170.0
    assert m["p95_ms"] in times  # interpolation used to report 10.51 s, which no answer took


def test_fixed_pipeline_baseline_follows_the_serving_profile(cfg, gateway):
    eng = make_engine(cfg, gateway)
    est = cfg.budgets.fixed_pipeline_estimate
    large = cfg.routing.routes[cfg.routing.fixed_route].tier
    assert eng.baseline_cost("fast") == cfg.models.models[large].cost(est.tokens_in, est.tokens_out)
    eco = cfg.models.profiles["economy"][large]
    assert eng.baseline_cost("economy") == cfg.models.models[eco].cost(
        est.tokens_in, est.tokens_out
    )
    assert set(eng.baselines()) == set(eng.profiles)


def test_fixed_pipeline_estimate_matches_the_measured_benchmark_cost():
    """The estimate is the benchmark's measured fixed-pipeline cost per question, not a guess
    (a guess of 1,400 / 600 tokens was 2.3 times too high and inflated every saving)."""
    import json
    from pathlib import Path

    from neuroroute.config import load_config

    root = Path(__file__).resolve().parents[1]
    c = load_config(root / "config")
    est = c.budgets.fixed_pipeline_estimate
    large = c.models.models[c.routing.routes[c.routing.fixed_route].tier]
    measured = json.loads((root / "docs/results.json").read_text())["strategies"]["fixed"]
    assert large.cost(est.tokens_in, est.tokens_out) == pytest.approx(
        measured["avg_cost_usd"], rel=0.05
    )
