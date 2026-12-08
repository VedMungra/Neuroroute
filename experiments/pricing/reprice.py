"""What the same routing decisions would save at other prices: the large model's price is
multiplied by k (a pricier large model, such as a frontier model behind the same router),
the small model's kept. Offline: router v3's decisions on the 358 held-out questions (the
live cost-aware policy, tau 0.80, router only: one answer, no checks or escalation) and the
stored token counts of each answer, re-priced. No model or search calls.

    uv run python experiments/pricing/reprice.py      # writes results.json here and
                                                      # docs/pricing.json for the dashboard

Accuracy is measured only with today's models; a different large model would answer
differently. This shows cost, not accuracy, and model tokens only (search fees apart).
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
MULTIPLIERS = (1, 2, 5, 10, 20, 50)


def main() -> None:
    cfg = load_config("config")
    routes = cfg.route_names
    fee = cfg.routing.web.usd_per_search
    tab: dict = {}
    for line in Path("data/oracle.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                tab.setdefault(r["id"], {})[r["route"]] = r
    items = [
        q
        for split in HELD_OUT
        for q in dataset.load_queries(split)
        if len(tab.get(q["id"], {})) == len(routes)
    ]
    feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
    P = RouterBundle.load(Path(cfg.routing.router.path)).predict_matrix(
        feats.build([q["query"] for q in items])
    )
    costs = {
        r: (cfg.routing.routes[r].usd or 0.0) + (fee if cfg.routing.routes[r].tool == "web" else 0)
        for r in routes
    }
    picks = [
        choose_route(
            dict(zip(routes, p, strict=True)), routes, cfg.routing.router.tau, costs=costs
        )[0]
        for p in P
    ]
    models = cfg.models.models

    def usd(row: dict, tier: str, k: float) -> float:
        m = models[tier]
        scale = k if tier == "large" else 1.0
        return scale * (row["tokens_in"] * m.price_in + row["tokens_out"] * m.price_out) / 1e6

    fixed_route = cfg.routing.fixed_route
    curve = []
    for k in MULTIPLIERS:
        nr = np.mean(
            [
                usd(tab[q["id"]][r], cfg.routing.routes[r].tier, k)
                for q, r in zip(items, picks, strict=True)
            ]
        )
        fx = np.mean([usd(tab[q["id"]][fixed_route], "large", k) for q in items])
        curve.append(
            {
                "large_price_x": k,
                "neuroroute_usd": float(nr),
                "fixed_usd": float(fx),
                "saving": float(1 - nr / fx),
            }
        )
    report = {
        "n": len(items),
        "basis": "router v3, tau 0.80, router only (rung 0); model tokens re-priced",
        "small_model": models["small"].id,
        "large_model": models["large"].id,
        "large_share": float(np.mean([cfg.routing.routes[r].tier == "large" for r in picks])),
        "curve": curve,
    }
    text = json.dumps(report, indent=2) + "\n"
    (HERE / "results.json").write_text(text)
    Path("docs/pricing.json").write_text(text)
    print(f"{len(items)} held-out questions; large model on {report['large_share']:.0%} of them")
    for c in curve:
        print(
            f"large x{c['large_price_x']:>3}: NeuroRoute ${c['neuroroute_usd'] * 1e6:8.0f}/M "
            f"fixed ${c['fixed_usd'] * 1e6:8.0f}/M  saving {c['saving']:6.1%}"
        )


if __name__ == "__main__":
    main()
