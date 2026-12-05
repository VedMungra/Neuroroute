"""Evaluation dataset for routing and escalation policies, from stored answers only.

dev = the 1,000 practice questions (dev+); test = the 150 held-out questions (test2).
Per question and route: each sample's correctness (re-scored with the current scorer), the
samples' canonical answers, the cost of one and of three samples, and latency.
Router probabilities: out-of-fold for dev (ExtraTrees, three fold shuffles), router_v2 for test.
"""

import json
import sys
from pathlib import Path

import numpy as np

from neuroroute.answers import canonical
from neuroroute.config import load_config
from neuroroute.eval import data as dataset
from neuroroute.eval.harness import ORACLE, oracle_table
from neuroroute.eval.scorers import score
from neuroroute.eval.train import assign_folds, label_matrix, oof_predictions
from neuroroute.router.features import FeatureBuilder
from neuroroute.router.model import RouterBundle
from neuroroute.tools.retrieval import Embedder

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
cfg = load_config(Path("config"))
routes = cfg.route_names
table = oracle_table(dataset.read_jsonl(ORACLE))
fb = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
splits = {
    "dev": [q for q in dataset.load_queries("dev+") if q.get("input") != "audio"],
    "test": [q for q in dataset.load_queries("test2") if q.get("input") != "audio"],
}
for name, qs in splits.items():
    n, R = len(qs), len(routes)
    S = -np.ones((n, R, 3), np.int8)  # per-sample correctness, -1 = no such sample
    C1, C3, LAT, ERR = (np.zeros((n, R)) for _ in range(4))
    canon = [[[] for _ in routes] for _ in qs]
    for i, q in enumerate(qs):
        for j, r in enumerate(routes):
            row = table[q["id"]][r]
            samples = row.get("samples") or [row.get("answer") or ""]
            for k, a in enumerate(samples[:3]):
                S[i, j, k] = int(bool(score(q["category"], a or "", q["gold"])["correct"]))
            canon[i][j] = [canonical(a or "") for a in samples[:3]]
            C1[i, j] = row.get("cost_usd") or 0.0
            C3[i, j] = row.get("cost_all_samples_usd") or C1[i, j]
            LAT[i, j] = row.get("latency_ms") or 0.0
            ERR[i, j] = 1.0 if row.get("error") else 0.0
    X = fb.build([q["query"] for q in qs])
    extra = {}
    if name == "dev":
        Ylab = label_matrix(qs, table, routes)
        for seed in (7, 11, 23):
            folds = assign_folds(qs, 5, seed)
            extra[f"P_oof_{seed}"] = oof_predictions("extratrees", X, Ylab, folds, routes)
            extra[f"folds_{seed}"] = folds
            print("oof done", seed, flush=True)
    else:
        extra["P_v2"] = RouterBundle.load(cfg.routing.router.path).predict_matrix(X)
    np.savez(out / f"{name}.npz", X=X, S=S, C1=C1, C3=C3, LAT=LAT, ERR=ERR, **extra)
    meta = {
        "routes": routes,
        "ids": [q["id"] for q in qs],
        "categories": [q["category"] for q in qs],
        "queries": [q["query"] for q in qs],
        "canon": canon,
    }
    (out / f"{name}_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    first = (S[:, :, 0] == 1).mean(0)
    print(name, n, "first-sample accuracy per route:", dict(zip(routes, np.round(first, 3))), flush=True)
