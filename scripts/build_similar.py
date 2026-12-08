"""Build the "why this route" index: router v3's 1,150 practice questions, their embeddings,
and which routes answered each correctly in the oracle run (the router's own training labels).
Offline: one local embedding per question, no model or search calls.

    uv run python scripts/build_similar.py        # writes models/similar_v1.npz
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from neuroroute.config import load_config
from neuroroute.eval import data as dataset
from neuroroute.eval.train import label_matrix
from neuroroute.tools.retrieval import Embedder

OUT = Path("models/similar_v1.npz")


def main() -> None:
    cfg = load_config("config")
    routes = cfg.route_names
    table: dict = {}
    for line in Path("data/oracle.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                table.setdefault(r["id"], {})[r["route"]] = r
    # The same pool router v3 was trained on (experiments/router_v3/train_eval.py).
    pool = [
        q
        for q in dataset.load_queries("dev+") + dataset.load_queries("easy")
        if q.get("input") != "audio"
    ]
    correct = label_matrix(pool, table, routes).astype(bool)
    vectors = Embedder(cfg.routing.retrieval.embed_model).embed([q["query"] for q in pool])
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    np.savez_compressed(
        OUT,
        questions=np.array([q["query"] for q in pool]),
        vectors=vectors.astype(np.float16),
        correct=correct,
        routes=np.array(routes),
        categories=np.array([q.get("category", "") for q in pool]),
    )
    print(f"wrote {OUT}: {len(pool)} practice questions, {OUT.stat().st_size / 1e6:.2f} MB")
    print("routes right per question:", correct.sum(axis=1).mean().round(2))


if __name__ == "__main__":
    main()
