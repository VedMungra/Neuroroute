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
