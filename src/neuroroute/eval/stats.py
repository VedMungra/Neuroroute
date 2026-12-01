"""Significance and calibration: McNemar on paired correctness, bootstrap interval on the
cost saving, expected calibration error."""

from __future__ import annotations

import itertools

import numpy as np


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    lat = np.array([r.get("latency_ms", 0.0) for r in rows])
    cats: dict[str, list[bool]] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(bool(r["correct"]))
    return {
        "n": n,
        "accuracy": float(np.mean([r["correct"] for r in rows])),
        "per_category": {k: float(np.mean(v)) for k, v in sorted(cats.items())},
        "avg_cost_usd": float(np.mean([r.get("cost_usd", 0.0) for r in rows])),
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "large_calls_rate": float(np.mean([bool(r.get("used_large")) for r in rows])),
        "escalation_rate": float(np.mean([r.get("escalations", 0) > 0 for r in rows])),
        "errors": sum(1 for r in rows if r.get("error")),
    }


def mcnemar_test(a: list[bool], b: list[bool]) -> dict:
    """Paired test: is the accuracy of a different from b? Exact binomial version."""
    from statsmodels.stats.contingency_tables import mcnemar

    a_, b_ = np.asarray(a, bool), np.asarray(b, bool)
    table = [
        [int(np.sum(a_ & b_)), int(np.sum(a_ & ~b_))],
        [int(np.sum(~a_ & b_)), int(np.sum(~a_ & ~b_))],
    ]
    res = mcnemar(table, exact=True)
    return {
        "table": table,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "a_only_correct": table[0][1],
        "b_only_correct": table[1][0],
    }


def bootstrap_saving(
    cost_a: list[float], cost_b: list[float], n_boot: int = 10000, seed: int = 0
) -> dict:
    """Saving of a relative to b, in percent of b's cost, with a 95% percentile interval.
    Queries are resampled in pairs."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(cost_a), np.asarray(cost_b)
    point = 100 * (1 - a.sum() / b.sum())
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = 100 * (1 - a[idx].sum(axis=1) / b[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"saving_pct": float(point), "ci95": [float(lo), float(hi)]}


def bootstrap_relative(
    x_a: list[float], x_b: list[float], q: float, n_boot: int = 5000, seed: int = 1
) -> dict:
    """Reduction of percentile q (e.g. 95 for p95 latency) of a relative to b, in percent."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(x_a), np.asarray(x_b)
    point = 100 * (1 - np.percentile(a, q) / np.percentile(b, q))
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    boots = 100 * (1 - np.percentile(a[idx], q, axis=1) / np.percentile(b[idx], q, axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"reduction_pct": float(point), "ci95": [float(lo), float(hi)]}


def expected_calibration_error(conf: list[float], correct: list[bool], bins: int = 10) -> dict:
    c, y = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    ece, table = 0.0, []
    for lo, hi in itertools.pairwise(edges):
        m = (c >= lo) & (c < hi if hi < 1 else c <= hi)
        if m.sum() == 0:
            continue
        acc, avg = float(y[m].mean()), float(c[m].mean())
        ece += m.mean() * abs(acc - avg)
        table.append(
            {"bin": [float(lo), float(hi)], "n": int(m.sum()), "confidence": avg, "accuracy": acc}
        )
    return {"ece": float(ece), "bins": table}
