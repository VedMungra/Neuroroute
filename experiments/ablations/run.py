"""What each part of NeuroRoute contributes: switch one off at a time on the 359 held-out
questions (test2, fresh, easy_test) and look up the answers each variant would have given.

Router-only variants come from the stored oracle answers (every route's answer to every
question), with router v3 and the live cost-aware policy. The full system's row (checks and
escalation on) is the end-to-end run in experiments/router_v3/rows.jsonl. No model calls.

    uv run python experiments/ablations/run.py
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from neuroroute.config import load_config
from neuroroute.eval import data as dataset
from neuroroute.router.features import FeatureBuilder
from neuroroute.router.model import RouterBundle
from neuroroute.router.policy import choose_route
from neuroroute.tools.retrieval import Embedder

HELD_OUT = ("test2", "fresh", "easy_test")
OUT = Path("experiments/ablations/results.json")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> None:
    cfg = load_config("config")
    routes, tau = cfg.route_names, cfg.routing.router.tau
    spec = cfg.routing.routes
    fee = cfg.routing.web.usd_per_search
    costs = {r: (spec[r].usd or 0.0) + (fee if spec[r].tool == "web" else 0.0) for r in routes}
    table: dict = defaultdict(dict)
    for line in Path("data/oracle.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                table[r["id"]][r["route"]] = r
    items = [
        q
        for s in HELD_OUT
        for q in dataset.load_queries(s)
        if len(table.get(q["id"], {})) == len(routes)
    ]
    feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
    router = RouterBundle.load(Path(cfg.routing.router.path))
    P = router.predict_matrix(feats.build([q["query"] for q in items]))
    probs = [dict(zip(routes, p, strict=True)) for p in P]

    def by_tool(*tools):
        return tuple(r for r in routes if spec[r].tool in tools)

    variants = {
        "NeuroRoute, router only": {"costs": costs},
        "without web search": {"costs": costs, "blocked": by_tool("web")},
        "without retrieval": {"costs": costs, "blocked": by_tool("rag")},
        "without the calculator": {"costs": costs, "blocked": by_tool("math")},
        "without the small model": {
            "costs": costs,
            "blocked": tuple(r for r in routes if spec[r].tier == "small"),
        },
        "without cost-aware order (search fee ignored)": {},
    }
    rows: dict[str, dict] = {}

    def record(name, picks):
        got = [table[q["id"]][r] for q, r in zip(items, picks, strict=True)]
        k = sum(g["correct"] for g in got)
        rows[name] = {
            "accuracy": k / len(items),
            "ci95": wilson(k, len(items)),
            "model_usd": float(np.mean([g["cost_usd"] for g in got])),
            "searches_per_100": 100 * float(np.mean([r.endswith("_web") for r in picks])),
        }

    for name, kw in variants.items():
        record(name, [choose_route(p, routes, tau, **kw)[0] for p in probs])
    record("fixed pipeline (always large + documents)", [cfg.routing.fixed_route] * len(items))
    record("always the small model", ["small"] * len(items))
    order = sorted(routes, key=costs.get)
    oracle = []
    for q in items:
        right = [r for r in order if table[q["id"]][r]["correct"]]
        oracle.append(right[0] if right else order[0])
    record("perfect router (cheapest route that was right)", oracle)

    # The full system, end to end (checks and escalation on), from the router v3 run.
    e2e = [
        json.loads(x)
        for x in Path("experiments/router_v3/rows.jsonl").read_text(encoding="utf-8").splitlines()
        if x
    ]
    full = [r for r in e2e if r["strategy"] == "neuroroute v3"]
    k = sum(r["correct"] for r in full)
    rows["NeuroRoute, full (checks and escalation)"] = {
        "accuracy": k / len(full),
        "ci95": wilson(k, len(full)),
        "model_usd": float(np.mean([r["cost_usd"] for r in full])),
        "searches_per_100": 100
        * float(np.mean([str(r.get("final_route", "")).endswith("web") for r in full])),
    }
    fixed, perfect = (
        rows["fixed pipeline (always large + documents)"],
        rows["perfect router (cheapest route that was right)"],
    )
    for name in ("NeuroRoute, router only", "NeuroRoute, full (checks and escalation)"):
        possible = fixed["model_usd"] - perfect["model_usd"]
        rows[name]["saving_captured"] = (fixed["model_usd"] - rows[name]["model_usd"]) / possible
    OUT.write_text(json.dumps({"n": len(items), "rows": rows}, indent=2) + "\n")
    print(f"{len(items)} held-out questions")
    for name, r in rows.items():
        cap = (
            f"  captures {100 * r['saving_captured']:.0f}% of the perfect saving"
            if "saving_captured" in r
            else ""
        )
        lo, hi = (100 * x for x in r["ci95"])
        print(
            f"  {name:48s} {100 * r['accuracy']:5.1f}% ({lo:.1f}-{hi:.1f})"
            f"  ${r['model_usd']:.6f}  searches/100 {r['searches_per_100']:5.1f}{cap}"
        )


if __name__ == "__main__":
    main()
