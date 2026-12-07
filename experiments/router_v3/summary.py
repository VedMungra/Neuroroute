"""The live router's result, from the per-question rows of end_to_end.py, for the dashboard,
the API and the docs: writes docs/live-router.json. No model calls.

    uv run python experiments/router_v3/summary.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neuroroute.eval import stats

ROWS = Path("experiments/router_v3/rows.jsonl")
OUT = Path("docs/live-router.json")


def compare(nr: list[dict], fx: list[dict]) -> dict:
    by = {(r["split"], r["id"]): r for r in fx}
    pairs = [(r, by[(r["split"], r["id"])]) for r in nr]
    a, b = [p[0] for p in pairs], [p[1] for p in pairs]
    lat = np.array([r["latency_ms"] for r in a])
    return {
        "n": len(pairs),
        "accuracy": float(np.mean([r["correct"] for r in a])),
        "fixed_accuracy": float(np.mean([r["correct"] for r in b])),
        "cost_usd": float(np.mean([r["cost_usd"] for r in a])),
        "fixed_cost_usd": float(np.mean([r["cost_usd"] for r in b])),
        "mcnemar_p": stats.mcnemar_test([r["correct"] for r in a], [r["correct"] for r in b])[
            "p_value"
        ],
        "cost_saving": stats.bootstrap_saving(
            [r["cost_usd"] for r in a], [r["cost_usd"] for r in b]
        ),
        "large_share": float(np.mean([bool(r.get("used_large")) for r in a])),
        "escalation_rate": float(np.mean([r.get("escalations", 0) > 0 for r in a])),
        "web_share": float(np.mean([str(r.get("final_route", "")).endswith("web") for r in a])),
        "p50_ms": float(np.percentile(lat, 50)),
        "p95_ms": float(np.percentile(lat, 95)),
        "fixed_p95_ms": float(np.percentile([r["latency_ms"] for r in b], 95)),
    }


def main() -> None:
    rows = [json.loads(x) for x in ROWS.read_text(encoding="utf-8").splitlines() if x]
    nr = [r for r in rows if r["strategy"] == "neuroroute v3"]
    fx = [r for r in rows if r["strategy"] == "fixed"]
    allq = compare(nr, fx)
    no_news = compare([r for r in nr if r["category"] != "current"], fx)
    sets = {s: compare([r for r in nr if r["split"] == s], fx) for s in sorted({r["split"] for r in nr})}
    cats = {}
    for c in sorted({r["category"] for r in nr}):
        sub = [r for r in nr if r["category"] == c]
        keys = {(r["split"], r["id"]) for r in sub}
        cats[c] = {
            "n": len(sub),
            "accuracy": float(np.mean([r["correct"] for r in sub])),
            "fixed_accuracy": float(
                np.mean([r["correct"] for r in fx if (r["split"], r["id"]) in keys])
            ),
        }
    s = allq["cost_saving"]
    headline = (
        f"Router v3 (live since 7 December), on {allq['n']} held-out questions, end to end: "
        f"{100 * allq['accuracy']:.1f}% accurate against {100 * allq['fixed_accuracy']:.1f}% for "
        f"the fixed pipeline (McNemar p = {allq['mcnemar_p']:.3f}) at {s['saving_pct']:.0f}% lower "
        f"model cost (95% CI {s['ci95'][0]:.0f}% to {s['ci95'][1]:.0f}%). Without the "
        f"{allq['n'] - no_news['n']} current-events questions, "
        f"{100 * no_news['accuracy']:.1f}% against {100 * no_news['fixed_accuracy']:.1f}% "
        f"(p = {no_news['mcnemar_p']:.2f}) at {no_news['cost_saving']['saving_pct']:.0f}% lower cost."
    )
    out = {
        "router": "v3",
        "since": "2026-12-07",
        "headline": headline,
        "all": allq,
        "without_current_events": no_news,
        "by_set": sets,
        "by_category": cats,
        "source": "experiments/router_v3/README.md",
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(headline)
    for name, v in [("all", allq), ("without news", no_news), *sets.items()]:
        cs = v["cost_saving"]
        print(
            f"  {name:13s} n={v['n']:3d} acc {100 * v['accuracy']:5.1f}% vs {100 * v['fixed_accuracy']:5.1f}% "
            f"p={v['mcnemar_p']:.3f} saving {cs['saving_pct']:5.1f}% [{cs['ci95'][0]:.0f},{cs['ci95'][1]:.0f}] "
            f"large {100 * v['large_share']:.0f}% esc {100 * v['escalation_rate']:.1f}% web {100 * v['web_share']:.1f}% "
            f"p50 {v['p50_ms']:.0f} p95 {v['p95_ms']:.0f} (fixed {v['fixed_p95_ms']:.0f})"
        )
    print("  by category:", {k: f"{100 * v['accuracy']:.0f}% vs {100 * v['fixed_accuracy']:.0f}% (n={v['n']})" for k, v in cats.items()})


if __name__ == "__main__":
    main()
