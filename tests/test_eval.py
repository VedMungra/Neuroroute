import numpy as np

from neuroroute.eval.harness import estimated_latency_ms, oracle_strategy
from neuroroute.eval.stats import (
    bootstrap_saving,
    expected_calibration_error,
    mcnemar_test,
    summarize,
)
from neuroroute.eval.train import fit_router, simulate_policy
from neuroroute.router.features import SIGNAL_NAMES, FeatureBuilder, signals


def test_latency_estimate_parallel_samples_sequential_rungs():
    steps = [
        {"kind": "route", "rung": 0, "latency_ms": 300},
        {"kind": "sample", "rung": 0, "latency_ms": 500},
        {"kind": "sample", "rung": 0, "latency_ms": 400},
        {"kind": "verify", "rung": 0, "latency_ms": 200},
        {"kind": "tool", "rung": 1, "latency_ms": 50},
        {"kind": "route", "rung": 1, "latency_ms": 900},
    ]
    assert estimated_latency_ms(steps) == 500 + 200 + 50 + 900


def test_oracle_picks_cheapest_correct():
    table = {
        "q1": {
            "small": {"correct": False, "cost_usd": 1},
            "large": {"correct": True, "cost_usd": 5},
        },
        "q2": {
            "small": {"correct": False, "cost_usd": 1},
            "large": {"correct": False, "cost_usd": 5},
        },
    }
    rows = oracle_strategy(
        [{"id": "q1", "category": "fact"}, {"id": "q2", "category": "fact"}],
        table,
        ["small", "large"],
    )
    assert rows[0]["route"] == "large" and rows[0]["correct"]
    assert rows[1]["route"] == "small" and not rows[1]["correct"]


def test_stats():
    a = [True] * 40 + [False] * 10
    b = [True] * 38 + [False] * 12
    m = mcnemar_test(a, b)
    assert m["p_value"] > 0.05 and m["a_only_correct"] == 2
    s = bootstrap_saving([1.0] * 50, [4.0] * 50)
    assert abs(s["saving_pct"] - 75) < 1e-9 and s["ci95"][0] <= 75 <= s["ci95"][1]
    e = expected_calibration_error([0.9] * 10, [True] * 9 + [False])
    assert abs(e["ece"]) < 1e-9
    summ = summarize([{"category": "fact", "correct": True, "cost_usd": 1, "latency_ms": 5}])
    assert summ["accuracy"] == 1.0


def test_signals_and_router_training():
    assert len(signals("How many apples?")) == len(SIGNAL_NAMES)
    rng = np.random.default_rng(0)
    qs = [f"How many {i} + {i} apples?" for i in range(30)] + [
        f"Who is person {i}?" for i in range(30)
    ]
    X = FeatureBuilder(None).build(qs)
    Y = np.array([[0, 1]] * 30 + [[1, 1]] * 30, float)  # math queries fail the plain route
    for kind in ("logreg", "xgboost", "knn"):
        b = fit_router(kind, X, Y, ["small", "small_math"], uses_embedding=False)
        P = b.predict_matrix(X)
        assert P[:30, 0].mean() < P[30:, 0].mean()
    C = np.array([[1.0, 2.0]] * 60)
    sim = simulate_policy(P, Y, C, ["small", "small_math"], 0.7)
    assert sim["accuracy"] > 0.9
    assert rng is not None


def test_folds_are_stratified_and_balanced():
    from neuroroute.eval.train import assign_folds

    items = [{"category": c} for c in ["fact"] * 10 + ["math"] * 5 + ["doc"] * 7]
    folds = assign_folds(items, k=5, seed=1)
    assert set(folds.tolist()) == set(range(5))
    for cat in ("fact", "math", "doc"):
        f = [int(folds[i]) for i, it in enumerate(items) if it["category"] == cat]
        counts = [f.count(k) for k in range(5)]
        assert max(counts) - min(counts) <= 1  # each category spread evenly over folds


def test_pick_tau_takes_cheapest_within_slack_of_fixed():
    from neuroroute.eval.train import pick_tau

    routes = ["small", "large_rag"]
    # small is right on 3 of 4, large_rag on 4 of 4; small costs 1, large_rag 10
    Y = np.array([[1, 1], [1, 1], [1, 1], [0, 1]], float)
    C = np.array([[1, 10]] * 4, float)
    P = np.array([[0.9, 0.95], [0.9, 0.95], [0.9, 0.95], [0.6, 0.95]])
    tau, sim, curve = pick_tau(P, Y, C, routes, fixed_accuracy=1.0, taus=[0.5, 0.7, 0.95])
    # τ 0.5 sends all to small (75%: too low); τ 0.7 sends the unsure one to large_rag (100%)
    assert tau == 0.7 and sim["accuracy"] == 1.0 and sim["avg_cost_usd"] == (3 + 10) / 4
    assert len(curve) == 3


def test_breakdown_leaves_out_current_events_and_counts_check_effects():
    from neuroroute.eval.report import _breakdown_lines, breakdown

    def row(strategy, i, cat, correct, cost, esc=0):
        return {
            "strategy": strategy,
            "id": i,
            "category": cat,
            "correct": correct,
            "cost_usd": cost,
            "escalations": esc,
        }

    rows = [
        row("fixed", "c1", "current", False, 4.0),
        row("neuroroute", "c1", "current", True, 2.0),
        row("neuroroute_no_escalation", "c1", "current", True, 1.0),
        row("fixed", "f1", "fact", True, 4.0),
        row("neuroroute", "f1", "fact", True, 2.0, esc=1),
        row("neuroroute_no_escalation", "f1", "fact", False, 1.0),
        row("fixed", "m1", "math", True, 4.0),
        row("neuroroute", "m1", "math", False, 1.0),
        row("neuroroute_no_escalation", "m1", "math", True, 1.0),
    ]
    b = breakdown(rows)
    w = b["without_current"]
    assert w["n"] == 2
    assert w["strategies"]["fixed"]["accuracy"] == 1.0
    assert w["strategies"]["neuroroute"]["accuracy"] == 0.5
    assert w["cost_saving"]["saving_pct"] == 62.5  # (2 + 1) vs (4 + 4)
    c = b["checks"]
    assert (c["n"], c["fixed_by_checks"], c["broken_by_checks"], c["escalated"]) == (3, 1, 1, 1)
    assert c["extra_cost_pct"] == 100 * (5 / 3 - 1)
    text = "\n".join(_breakdown_lines(b))
    assert "## Without current events" in text and "## What the confidence checks added" in text


def test_web_search_fees_count_web_routes_and_add_the_per_search_price():
    from neuroroute.eval.report import TAVILY_USD_PER_SEARCH, _breakdown_lines, breakdown

    def row(strategy, i, cat, route, final_route, cost):
        return {
            "strategy": strategy,
            "id": i,
            "category": cat,
            "correct": True,
            "cost_usd": cost,
            "route": route,
            "final_route": final_route,
        }

    rows = [
        row("fixed", "c1", "current", "large_rag", "large_rag", 0.0004),
        row("neuroroute", "c1", "current", "small_web", "small_web", 0.0002),
        row("fixed", "f1", "fact", "large_rag", "large_rag", 0.0004),
        row("neuroroute", "f1", "fact", "small", "small", 0.0001),
        row("fixed", "d1", "doc", "large_rag", "large_rag", 0.0004),
        row("neuroroute", "d1", "doc", "small_rag", "small_web", 0.0003),  # escalated onto web
    ]
    ws = breakdown(rows)["web_search"]
    nr, fx = ws["strategies"]["neuroroute"], ws["strategies"]["fixed"]
    assert (nr["questions"], nr["n"], fx["questions"]) == (2, 3, 0)
    assert ws["usd_per_search"] == TAVILY_USD_PER_SEARCH
    text = "\n".join(_breakdown_lines(breakdown(rows)))
    assert "## Web search fees" in text and "2 of 3" in text
    with_fees = 0.0002 + TAVILY_USD_PER_SEARCH * 2 / 3
    assert f"${with_fees:.6f}" in text
    assert "above it, NeuroRoute costs more per question" in text


def test_headline_claims_only_what_the_tests_support():
    from neuroroute.eval.report import headline

    def res(p, save, save_ci, red, red_ci):
        return {
            "strategies": {"neuroroute": {"accuracy": 0.85}, "fixed": {"accuracy": 0.75}},
            "significance": {
                "mcnemar": {"p_value": p},
                "cost_saving": {"saving_pct": save, "ci95": save_ci},
                "p95_latency": {"reduction_pct": red, "ci95": red_ci},
            },
        }

    h = headline(res(0.006, 36, [16, 52], 9, [-206, 39]))
    assert "10.0 points more accurate" in h and "36% cheaper" in h
    assert "no clear change" in h
    h = headline(res(0.4, 5, [-3, 12], 20, [5, 30]))
    assert "within noise" in h and "not clearly cheaper" in h and "fell by 20%" in h
