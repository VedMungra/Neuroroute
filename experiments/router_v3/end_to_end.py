"""End to end on held-out questions: the live engine (router, answer checks, escalation, the
cost-aware policy) with router v2 or v3, against the fixed pipeline. Model and search calls go
through the replay cache, so anything the oracle already asked is free.

    uv run python experiments/router_v3/end_to_end.py easy_test test2 fresh

Costs are model tokens only, as in the benchmark; searches are counted separately. Writes
experiments/router_v3/end_to_end.json. Does not touch docs/results.* (the 2 December
benchmark of router v1).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from neuroroute.eval import cli, stats
from neuroroute.eval import data as dataset
from neuroroute.eval.harness import run_strategy
from neuroroute.router.features import FeatureBuilder
from neuroroute.router.model import LearnedRouter, RouterBundle
from neuroroute.tools.retrieval import Embedder

OUT = Path("experiments/router_v3/end_to_end.json")
ROWS = Path("experiments/router_v3/rows.jsonl")
ROUTERS = {"v2": "models/router_v2.joblib", "v3": "models/router_v3.joblib"}


def main() -> None:
    splits = sys.argv[1:] or ["easy_test"]
    comp, replay = cli._components()
    feats = FeatureBuilder(Embedder(comp.cfg.routing.retrieval.embed_model))
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    all_rows: dict[str, list[dict]] = {}
    for split in splits:
        items = [q for q in dataset.load_queries(split) if q.get("input") != "audio"]
        res: dict = {}
        res["fixed"] = cli._run(run_strategy(comp, items, "fixed", 4))
        for name, path in ROUTERS.items():
            comp.engine.router = LearnedRouter(RouterBundle.load(Path(path)), feats)
            res[f"neuroroute {name}"] = cli._run(run_strategy(comp, items, "auto", 4))
        summ = {k: stats.summarize(v) for k, v in res.items()}
        by_fixed = {r["id"]: r for r in res["fixed"]}
        for name in ROUTERS:
            rows = res[f"neuroroute {name}"]
            pairs = [(r, by_fixed[r["id"]]) for r in rows]
            summ[f"neuroroute {name}"]["vs_fixed"] = {
                "mcnemar": stats.mcnemar_test(
                    [a["correct"] for a, _ in pairs], [b["correct"] for _, b in pairs]
                ),
                "cost_saving": stats.bootstrap_saving(
                    [a["cost_usd"] for a, _ in pairs], [b["cost_usd"] for _, b in pairs]
                ),
                "web_route_share": float(
                    np.mean([str(r.get("final_route", "")).endswith("web") for r in rows])
                ),
            }
        out[split] = {"n": len(items), "summary": summ}
        for k, v in res.items():
            all_rows.setdefault(k, []).extend({**r, "split": split} for r in v)
        print(f"\n== {split}: {len(items)} questions")
        for k, s in summ.items():
            extra = ""
            if "vs_fixed" in s:
                v = s["vs_fixed"]
                extra = (
                    f"  saving {v['cost_saving']['saving_pct']:5.1f}% "
                    f"(95% CI {v['cost_saving']['ci95'][0]:.0f} to {v['cost_saving']['ci95'][1]:.0f})"
                    f"  McNemar p {v['mcnemar']['p_value']:.3f}"
                )
            print(
                f"  {k:16s} acc {s['accuracy']:6.1%}  ${s['avg_cost_usd']:.6f}  "
                f"large {s['large_calls_rate']:5.1%}  escalated {s['escalation_rate']:5.1%}{extra}"
            )
        OUT.write_text(json.dumps(out, indent=2))
    if len(splits) > 1:
        pooled(out, all_rows, splits)
    print(f"\nreplay hits {replay.hits}, paid calls {replay.misses}; wrote {OUT}")


def pooled(out: dict, all_rows: dict[str, list[dict]], splits: list[str]) -> None:
    """Every held-out question together: one McNemar test and one bootstrap per router."""
    summ = {k: stats.summarize(v) for k, v in all_rows.items()}
    by_fixed = {(r["split"], r["id"]): r for r in all_rows["fixed"]}
    for name in ROUTERS:
        pairs = [(r, by_fixed[(r["split"], r["id"])]) for r in all_rows[f"neuroroute {name}"]]
        summ[f"neuroroute {name}"]["vs_fixed"] = {
            "mcnemar": stats.mcnemar_test(
                [a["correct"] for a, _ in pairs], [b["correct"] for _, b in pairs]
            ),
            "cost_saving": stats.bootstrap_saving(
                [a["cost_usd"] for a, _ in pairs], [b["cost_usd"] for _, b in pairs]
            ),
        }
    n = len(all_rows["fixed"])
    out["pooled"] = {"splits": splits, "n": n, "summary": summ}
    OUT.write_text(json.dumps(out, indent=2))
    with ROWS.open("w", encoding="utf-8", newline="\n") as f:
        for k, v in all_rows.items():
            for r in v:
                f.write(json.dumps({"strategy": k, **r}) + "\n")
    print(f"\n== pooled: {n} questions ({', '.join(splits)})")
    for k, s in summ.items():
        v = s.get("vs_fixed")
        extra = ""
        if v:
            lo, hi = v["cost_saving"]["ci95"]
            extra = (
                f"  saving {v['cost_saving']['saving_pct']:.1f}% (95% CI {lo:.0f} to {hi:.0f})"
                f"  McNemar p {v['mcnemar']['p_value']:.4f}"
            )
        print(f"  {k:16s} acc {s['accuracy']:6.1%}  ${s['avg_cost_usd']:.6f}{extra}")


if __name__ == "__main__":
    main()
