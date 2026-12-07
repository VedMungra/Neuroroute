"""Router v3: v2's method (ExtraTrees with Platt calibration) trained on v2's 1,000 practice
questions plus 150 easy everyday ones, compared with v2 on questions neither saw. Offline:
labels and costs come from the stored oracle answers; no model or search calls.

    uv run python experiments/router_v3/train_eval.py          # writes models/router_v3.joblib

Held-out sets: test2 (50 trivia, 50 maths, 50 document questions; web answers re-run on
7 December with a working search quota), fresh (the benchmark's 158, with 18 current events)
and easy_test (51 easy everyday questions). Router-only accuracy (rung 0) at tau = 0.80.
Policies: "v2 policy" (routes in config order, the search fee ignored) and "cost-aware"
(routes by measured cost, search fee included), the policy now live.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from neuroroute.config import load_config
from neuroroute.eval import data as dataset
from neuroroute.eval.train import fit_router, label_matrix
from neuroroute.router.features import FeatureBuilder
from neuroroute.router.model import RouterBundle
from neuroroute.router.policy import choose_route
from neuroroute.tools.retrieval import Embedder

OUT = Path("models/router_v3.joblib")
REPORT = Path("experiments/router_v3/results.json")
FEE = 0.008
HELD_OUT = ("test2", "fresh", "easy_test")


def table() -> dict:
    t: dict = defaultdict(dict)
    for line in Path("data/oracle.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                t[r["id"]][r["route"]] = r
    return t


def main() -> None:
    cfg = load_config("config")
    routes = cfg.route_names
    tau = cfg.routing.router.tau
    tab = table()
    feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))

    pool = [
        q
        for q in dataset.load_queries("dev+") + dataset.load_queries("easy")
        if q.get("input") != "audio"
    ]
    X = feats.build([q["query"] for q in pool])
    Y = label_matrix(pool, tab, routes)
    v3 = fit_router("extratrees", X, Y, routes, feats.uses_embedding)
    v3.metrics = {
        "pool": "dev+ and easy",
        "n_train": len(pool),
        "kind": "extratrees",
        "note": "v2's method; 150 easy everyday questions added (experiments/easy_set)",
    }
    v3.save(OUT)
    OUT.with_suffix(".metrics.json").write_text(json.dumps(v3.metrics, indent=2))
    print(f"saved {OUT} (extratrees on {len(pool)} practice questions)")

    v2 = RouterBundle.load(Path("models/router_v2.joblib"))
    costs = {
        r: (cfg.routing.routes[r].usd or 0.0) + (FEE if cfg.routing.routes[r].tool == "web" else 0)
        for r in routes
    }
    report: dict = {"tau": tau, "fee": FEE, "splits": {}}
    for split in HELD_OUT:
        items = [q for q in dataset.load_queries(split) if len(tab.get(q["id"], {})) == len(routes)]
        Xs = feats.build([q["query"] for q in items])
        fixed = [tab[q["id"]][cfg.routing.fixed_route] for q in items]
        rows = {
            "fixed pipeline": {
                "accuracy": float(np.mean([f["correct"] for f in fixed])),
                "model_usd": float(np.mean([f["cost_usd"] for f in fixed])),
                "searches": 0.0,
                "large_share": 1.0,
            }
        }
        for name, bundle in (("v2", v2), ("v3", v3)):
            P = bundle.predict_matrix(Xs)
            for pol, kw in (("v2 policy", {}), ("cost-aware", {"costs": costs})):
                picks = [
                    choose_route(dict(zip(routes, p, strict=True)), routes, tau, **kw)[0] for p in P
                ]
                got = [tab[q["id"]][r] for q, r in zip(items, picks, strict=True)]
                rows[f"router {name}, {pol}"] = {
                    "accuracy": float(np.mean([g["correct"] for g in got])),
                    "model_usd": float(np.mean([g["cost_usd"] for g in got])),
                    "searches": float(np.mean([r.endswith("_web") for r in picks])),
                    "large_share": float(np.mean([r.startswith("large") for r in picks])),
                }
        report["splits"][split] = {"n": len(items), "rows": rows}
        print(f"\n== {split} ({len(items)} questions)")
        for name, m in rows.items():
            total = m["model_usd"] + m["searches"] * FEE
            print(
                f"  {name:30s} acc {m['accuracy']:6.1%}  model ${m['model_usd']:.6f}  "
                f"large {m['large_share']:5.1%}  searches/100 {100 * m['searches']:5.1f}  "
                f"total ${total:.6f}"
            )
    REPORT.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
