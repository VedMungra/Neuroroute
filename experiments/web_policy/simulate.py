"""Web search policy study, offline: which route each policy picks for the held-out questions,
scored from the stored oracle answers (data/oracle.jsonl). No model or search calls.

    uv run python experiments/web_policy/simulate.py [--router models/router_v2.joblib]

Accuracy and cost are router-only (rung 0), as in docs/practice-1000.md. "Searches" counts
questions sent to the web route; "total" adds the search fee at the paid rate.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from neuroroute.config import load_config
from neuroroute.eval import data as dataset
from neuroroute.router.policy import choose_route
from neuroroute.tools.retrieval import Embedder
from neuroroute.wiring import load_router

FEE = 0.008


def oracle_table() -> dict:
    t: dict = defaultdict(dict)
    for line in Path("data/oracle.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                t[r["id"]][r["route"]] = r
    return t


def route_costs(table: dict, routes: list[str], fee: float) -> dict[str, float]:
    """Mean measured model cost per route over every oracle row, plus the search fee."""
    out = {}
    for r in routes:
        v = [row[r]["cost_usd"] for row in table.values() if r in row]
        out[r] = float(np.mean(v)) + (fee if r.endswith("_web") else 0.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", default="")
    ap.add_argument("--splits", default="fresh,test2")
    args = ap.parse_args()
    cfg = load_config("config")
    routes = cfg.route_names
    router, kind = load_router(cfg, Embedder(cfg.routing.retrieval.embed_model), args.router or None)
    table = oracle_table()
    costs = route_costs(table, routes, FEE)
    tau = cfg.routing.router.tau
    print(f"router {kind}, tau {tau}; expected cost per route (web incl. ${FEE} fee):")
    print("  " + ", ".join(f"{r} ${c:.6f}" for r, c in sorted(costs.items(), key=lambda x: x[1])))

    policies = {
        "current (config order, fee ignored)": {},
        "cost order incl. fee": {"costs": costs},
        "+ near-tie 0.03": {"costs": costs, "tie": 0.03},
        "+ near-tie 0.05": {"costs": costs, "tie": 0.05},
        "+ near-tie 0.10": {"costs": costs, "tie": 0.10},
    }
    for split in args.splits.split(","):
        items = [q for q in dataset.load_queries(split) if q["id"] in table]
        if not items:
            continue
        probs = asyncio.run(_predict(router, items))
        fixed = [table[q["id"]][cfg.routing.fixed_route] for q in items]
        print(f"\n== {split}: {len(items)} questions, "
              f"{sum(q['category'] == 'current' for q in items)} current events")
        print(f"  {'fixed pipeline':38s} acc {np.mean([f['correct'] for f in fixed]):6.1%}  "
              f"model ${np.mean([f['cost_usd'] for f in fixed]):.6f}  searches   0.0  "
              f"total ${np.mean([f['cost_usd'] for f in fixed]):.6f}")
        for name, kw in policies.items():
            acc, model, searches = [], [], []
            for q, p in zip(items, probs, strict=True):
                r, _ = choose_route(p, routes, tau, **kw)
                row = table[q["id"]][r]
                acc.append(row["correct"])
                model.append(row["cost_usd"])
                searches.append(r.endswith("_web"))
            m, s = float(np.mean(model)), float(np.mean(searches))
            print(f"  {name:38s} acc {np.mean(acc):6.1%}  model ${m:.6f}  "
                  f"searches {100 * s:5.1f}  total ${m + s * FEE:.6f}")


async def _predict(router, items):
    return [await router.predict(q["query"], q.get("input") == "audio") for q in items]


if __name__ == "__main__":
    main()
