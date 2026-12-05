"""Retrieval-aware routing: does telling the router how well the document collection matches
the question help? Same ExtraTrees, same folds, extra features; nested CV on the 1,000
practice questions, paired against the current features."""

from __future__ import annotations

import json
import math
import re
import collections

import numpy as np

from neuroroute.config import load_config
from neuroroute.eval import data as dataset
from neuroroute.eval.harness import ORACLE, oracle_table
from neuroroute.eval.train import label_matrix, oof_predictions
from neuroroute.tools.retrieval import Embedder

from search import Cfg, d, run

ROOT = ""
cfg = load_config(__import__("pathlib").Path("config"))
routes = cfg.route_names
passages = [json.loads(l) for l in open("data/passages.jsonl", encoding="utf-8")]
emb = Embedder(cfg.routing.retrieval.embed_model)
PE = emb.embed([p["text"] for p in passages])  # what the index holds

tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
STOP = set(
    "the a an of in on at to for and or is was were are be by with as from that this which what"
    " who whom whose when where why how did does do it its his her their they he she".split()
)
docs = [[t for t in tok(p.get("title", "") + " " + p["text"]) if t not in STOP] for p in passages]
N = len(docs)
avgdl = sum(map(len, docs)) / N
df = collections.Counter(t for x in docs for t in set(x))
tfs = [collections.Counter(x) for x in docs]


def bm25_top(q: str) -> tuple[float, float]:
    s = np.zeros(N)
    qt = [x for x in tok(q) if x not in STOP]
    for t in set(qt):
        if t not in df:
            continue
        idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
        for i, tf in enumerate(tfs):
            f = tf.get(t)
            if f:
                s[i] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(docs[i]) / avgdl))
    top = np.sort(s)[::-1]
    norm = max(1.0, len(set(qt)))
    return top[0] / norm, (top[0] - top[1]) / norm


def ret_features(queries: list[str], use_bm25: bool) -> np.ndarray:
    Q = emb.embed(queries)
    S = Q @ PE.T
    top = -np.sort(-S, axis=1)[:, :10]
    cols = [top[:, 0], top[:, 0] - top[:, 1], top[:, 0] - top[:, 3:10].mean(1), top[:, :4].mean(1)]
    if use_bm25:
        b = np.array([bm25_top(q) for q in queries])
        cols += [b[:, 0], b[:, 1]]
    return np.column_stack(cols).astype(np.float32)


if __name__ == "__main__":
    table = oracle_table(dataset.read_jsonl(ORACLE))
    qs = [q for q in dataset.load_queries("dev+") if q.get("input") != "audio"]
    assert [q["id"] for q in qs] == json.load(open(__import__("sim").ROOT / "dev_meta.json"))["ids"]
    Y = label_matrix(qs, table, routes)
    texts = [q["query"] for q in qs]
    RF = {False: ret_features(texts, False), True: ret_features(texts, True)}
    cats = np.array(d.cats)
    for c in ("fact", "doc", "math", "current"):
        print(c, "top1 cos mean", RF[True][cats == c, 0].mean().round(3), "bm25 top", RF[True][cats == c, 4].mean().round(3))
    out = {}
    for name, X in (
        ("current features", d.X),
        ("+ dense match", np.hstack([d.X, RF[False]])),
        ("+ dense + bm25 match", np.hstack([d.X, RF[True]])),
    ):
        res = []
        for seed in (7, 11, 23):
            folds = d.extra[f"folds_{seed}"]
            P = d.extra[f"P_oof_{seed}"] if name == "current features" else oof_predictions(
                "extratrees", X, Y, folds, routes
            )
            out[(name, seed)] = P
            for tau in (0.7, 0.8, 0.9):
                c, k, w, _, final = run(P, Cfg(tau=tau), d.C1.mean(0))
                res.append((seed, tau, c, k, w, final))
        for tau in (0.7, 0.8, 0.9):
            rr = [r for r in res if r[1] == tau]
            acc = np.mean([r[2].mean() for r in rr])
            cost = np.mean([r[3].mean() for r in rr])
            web = np.mean([r[4].mean() for r in rr])
            large = np.mean([np.isin(r[5], [4, 5]).mean() for r in rr])
            lr = np.mean([(r[5] == 5).mean() for r in rr])
            print(f"{name:24s} tau {tau}: acc {acc:.4f} cost {cost*1e6:6.1f} web {web:.3f} large-tier {large:.3f} large_rag {lr:.3f}", flush=True)
    np.savez(__import__("sim").ROOT / "P_retfeat.npz", **{f"{k[0]}|{k[1]}": v for k, v in out.items()}, RF_dense=RF[False], RF_bm25=RF[True])
