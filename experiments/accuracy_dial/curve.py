"""The accuracy dial: what each confidence bar (tau) costs and buys, on the 358 held-out
questions no router saw (the 359 of experiments/router_v3 with every route's stored answer).
Offline: router v3's predictions, the live cost-aware policy, and the stored answer of the
route it picks (rung 0, one answer, no checks or escalation). No model or search calls.

    uv run python experiments/accuracy_dial/curve.py      # writes results.json here and
                                                          # docs/accuracy-dial.json (dashboard)

The live dial (config/routing.yaml `router.levels`) picks three of these bars.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neuroroute.config import load_config
from neuroroute.eval import data as dataset
from neuroroute.router.features import FeatureBuilder
from neuroroute.router.model import RouterBundle
from neuroroute.router.policy import choose_route
from neuroroute.tools.retrieval import Embedder

HERE = Path(__file__).parent
HELD_OUT = ("test2", "fresh", "easy_test")
TAUS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def table() -> dict:
    t: dict = {}
    for line in Path("data/oracle.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                t.setdefault(r["id"], {})[r["route"]] = r
    return t


def main() -> None:
    cfg = load_config("config")
    routes = cfg.route_names
    fee = cfg.routing.web.usd_per_search
    tab = table()
    items = [
        q
        for split in HELD_OUT
        for q in dataset.load_queries(split)
        if len(tab.get(q["id"], {})) == len(routes)
    ]
    feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
    bundle = RouterBundle.load(Path(cfg.routing.router.path))
    P = bundle.predict_matrix(feats.build([q["query"] for q in items]))
    costs = {
        r: (cfg.routing.routes[r].usd or 0.0) + (fee if cfg.routing.routes[r].tool == "web" else 0)
        for r in routes
    }
    fixed = [tab[q["id"]][cfg.routing.fixed_route] for q in items]
    fixed_acc = float(np.mean([f["correct"] for f in fixed]))
    fixed_usd = float(np.mean([f["cost_usd"] for f in fixed]))
    rows = []
    for tau in TAUS:
        picks = [
            choose_route(dict(zip(routes, p, strict=True)), routes, tau, costs=costs)[0] for p in P
        ]
        got = [tab[q["id"]][r] for q, r in zip(items, picks, strict=True)]
        usd = float(np.mean([g["cost_usd"] for g in got]))
        rows.append(
            {
                "tau": tau,
                "accuracy": float(np.mean([g["correct"] for g in got])),
                "model_usd": usd,
                "saving_vs_fixed": 1 - usd / fixed_usd,
                "small_share": float(np.mean([r.startswith("small") for r in picks])),
                "search_share": float(np.mean([r.endswith("_web") for r in picks])),
            }
        )
    report = {
        "n": len(items),
        "held_out": list(HELD_OUT),
        "router": cfg.routing.router.path,
        "note": "router only (rung 0, one answer): the live system adds checks and escalation",
        "fixed": {"accuracy": fixed_acc, "model_usd": fixed_usd},
        "curve": rows,
    }
    report["levels"] = {
        **cfg.routing.router.levels,
        cfg.routing.router.default_level: cfg.routing.router.tau,
    }
    text = json.dumps(report, indent=2) + "\n"
    (HERE / "results.json").write_text(text)
    Path("docs/accuracy-dial.json").write_text(text)
    print(f"{len(items)} held-out questions; fixed pipeline {fixed_acc:.1%} at ${fixed_usd:.6f}")
    for r in rows:
        print(
            f"tau {r['tau']:.2f}: {r['accuracy']:6.1%}  ${r['model_usd']:.6f}  "
            f"saving {r['saving_vs_fixed']:6.1%}  small {r['small_share']:5.1%}  "
            f"search {r['search_share']:5.1%}"
        )


if __name__ == "__main__":
    main()
