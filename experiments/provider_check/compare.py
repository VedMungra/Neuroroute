"""Groq (stored oracle answers) against DeepInfra (run.py) on the same 150 held-out questions.
Per route: accuracy (strict and fair scorer), paired McNemar test, billed cost, latency, errors.
Then router v2 (tau = 0.80) and the fixed pipeline with each provider's answers. No model calls.

    $env:PYTHONPATH = "experiments/policy_study;experiments/scorer_study"
    uv run --extra eval python experiments/provider_check/compare.py
"""

from __future__ import annotations

import json
from pathlib import Path

import fair
import numpy as np
import sim
from neuroroute.eval import data as dataset
from neuroroute.eval.scorers import score
from neuroroute.eval.stats import mcnemar_test

HERE = Path(__file__).parent
ROUTES = ["small", "small_math", "small_rag", "large", "large_rag"]
q = {x["id"]: x for x in dataset.load_queries("test2")}
groq = {(r["id"], r["route"]): r for r in dataset.read_jsonl(Path("data/oracle.jsonl")) if r["id"] in q}
deep = {(r["id"], r["route"]): r for r in dataset.read_jsonl(HERE / "deepinfra_test2.jsonl")}
ids = [i for i in q if all((i, r) in deep for r in ROUTES)]
print(f"{len(ids)} of {len(q)} questions have all five DeepInfra routes")


def right(row, scorer):
    a = row.get("answer") or ""
    item = q[row["id"]]
    return bool(fair.score(item["category"], a, item["gold"])) if scorer == "fair" else bool(
        score(item["category"], a, item["gold"])["correct"]
    )


def pct(v):
    return f"{100 * np.mean(v):.1f}%"


lines = ["| Route | Groq strict | DeepInfra strict | Groq fair | DeepInfra fair | McNemar p (fair) "
         "| Groq cost/q | DeepInfra cost/q | Groq p50 / p95 ms | DeepInfra p50 / p95 ms | DeepInfra errors |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
summary = {}
for r in ROUTES:
    g = [groq[(i, r)] for i in ids]
    d = [deep[(i, r)] for i in ids]
    gs, ds = [right(x, "strict") for x in g], [right(x, "strict") for x in d]
    gf, df = [right(x, "fair") for x in g], [right(x, "fair") for x in d]
    p = mcnemar_test(df, gf)["p_value"]
    gc = np.mean([x.get("cost_all_samples_usd") or x.get("cost_usd") or 0 for x in g])
    dc = np.mean([x.get("cost_all_samples_usd") or x.get("cost_usd") or 0 for x in d])
    gl = [x.get("latency_ms") or 0 for x in g]
    dl = [x.get("latency_ms") or 0 for x in d if not x.get("error")]
    err = sum(1 for x in d if x.get("error"))
    summary[r] = {"groq_fair": float(np.mean(gf)), "deep_fair": float(np.mean(df)), "groq_cost": gc, "deep_cost": dc}
    lines.append(
        f"| {r} | {pct(gs)} | {pct(ds)} | {pct(gf)} | {pct(df)} | {p:.2f} | ${gc:.6f} | ${dc:.6f} "
        f"| {np.percentile(gl, 50):.0f} / {np.percentile(gl, 95):.0f} "
        f"| {np.percentile(dl, 50):.0f} / {np.percentile(dl, 95):.0f} | {err} |"
    )
print("\n".join(lines))

# Router v2 and the fixed pipeline, first answer of the chosen route (cost: all samples taken,
# as the oracle bills them). small_web keeps its stored Groq answer: it was not re-run.
t = sim.load("test")
meta = json.loads((sim.ROOT / "test_meta.json").read_text(encoding="utf-8"))
picks = sim.choose(t.extra["P_v2"], 0.8)
pos = {i: k for k, i in enumerate(meta["ids"])}
for label, table in (("Groq", groq), ("DeepInfra", deep)):
    for name, choose in (("router v2", lambda i: t.routes[picks[pos[i]]]), ("fixed pipeline", lambda i: "large_rag")):
        rows = []
        for i in ids:
            route = choose(i)
            rows.append((table if route in ROUTES else groq)[(i, route)])
        acc_s = np.mean([right(x, "strict") for x in rows])
        acc_f = np.mean([right(x, "fair") for x in rows])
        cost = np.mean([x.get("cost_usd") or 0 for x in rows])
        lat = [x.get("latency_ms") or 0 for x in rows]
        print(f"{label:9} {name:15} strict {100*acc_s:.1f}%  fair {100*acc_f:.1f}%  first-answer cost ${cost:.6f}"
              f"  p50 {np.percentile(lat, 50):.0f} ms  p95 {np.percentile(lat, 95):.0f} ms")
billed = sum(r.get("cost_all_samples_usd") or r.get("cost_usd") or 0 for r in deep.values())
print(f"DeepInfra run billed ${billed:.4f} in total")
