"""NeuroRoute (the live engine: router v3, checks, escalation) against the fixed pipeline on
the 1,000 unseen questions of build.py. The document index is built in memory (the existing
passages plus the new questions' own), so Docker data and data/ are not touched.

    uv run --extra eval python experiments/thousand/run.py preview   # routes only, free
    uv run --extra eval python experiments/thousand/run.py run       # paid, stops at STOP_USD
    uv run --extra eval python experiments/thousand/run.py report    # from the saved rows

Costs are model tokens, as in the other benchmarks; web searches are counted separately.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import httpx
import numpy as np

from neuroroute import wiring
from neuroroute.config import load_config
from neuroroute.eval import cli, stats
from neuroroute.eval import data as dataset
from neuroroute.eval.harness import run_strategy
from neuroroute.logs import configure_logging
from neuroroute.router.policy import choose_route
from neuroroute.settings import get_settings
from neuroroute.tools.retrieval import Embedder

HERE = Path(__file__).parent
ROWS = HERE / "rows.jsonl"
OUT = HERE / "results.json"
STOP_USD = 0.80  # hard stop, measured by OpenRouter's own usage figure
CHUNK = 40
STRATEGIES = (("fixed", "fixed"), ("neuroroute", "auto"))


def questions() -> list[dict]:
    return dataset.read_jsonl(HERE / "questions.jsonl")


async def preview() -> None:
    cfg = load_config("config")
    router, _ = wiring.load_router(cfg, Embedder(cfg.routing.retrieval.embed_model))
    routes = cfg.routing.routes
    fee = cfg.routing.web.usd_per_search
    costs = {r: (s.usd or 0) + (fee if s.tool == "web" else 0) for r, s in routes.items()}
    picks = []
    for q in questions():
        p = await router.predict(q["query"], False)
        r, _ = choose_route(p, cfg.route_names, cfg.routing.router.tau, costs=costs)
        picks.append(r)
    mix = Counter(picks)
    print("routes the router would start with:", dict(mix.most_common()))
    est = sum((routes[r].usd or 0) + (routes[cfg.routing.fixed_route].usd or 0) for r in picks)
    print(f"first-route model cost, both pipelines: ${est:.2f} (checks and escalation extra)")
    print("web searches expected at least:", mix.get("small_web", 0))


def openrouter_usage() -> float:
    key = get_settings().openrouter_api_key.get_secret_value()
    r = httpx.get(
        "https://openrouter.ai/api/v1/key",
        headers={"Authorization": f"Bearer {key}"},
        timeout=30,
    )
    r.raise_for_status()
    return float(r.json()["data"]["usage"])


def saved_rows() -> list[dict]:
    return dataset.read_jsonl(ROWS) if ROWS.exists() else []


def save(rows: list[dict]) -> None:
    dataset.write_jsonl(ROWS, rows)


async def run() -> None:
    configure_logging("ERROR")
    s = get_settings()
    replay = cli.ReplayCache(cli.REPLAY)
    web = cli.CachedWebSearch(cli.WebSearch(s.tavily_api_key.get_secret_value()), replay)
    comp = await wiring.build(s, for_eval=True, replay=replay, web=web, today=cli._eval_date())

    from qdrant_client import AsyncQdrantClient

    comp.retriever.client = AsyncQdrantClient(location=":memory:")
    await comp.retriever.ensure_collection()
    passages = dataset.read_jsonl(dataset.PASSAGES)
    passages += dataset.read_jsonl(HERE / "new_passages.jsonl")
    n = await comp.retriever.upsert(passages, batch=32)
    print(f"indexed {n} passages in memory", flush=True)

    items = questions()
    rows = [r for r in saved_rows() if not r.get("error")]  # errored ones are retried
    done = {(r["strategy"], r["id"]) for r in rows}
    start = openrouter_usage()
    base = float(sum(r["cost_usd"] for r in rows))
    for i in range(0, len(items), CHUNK):
        chunk = items[i : i + CHUNK]
        for name, mode in STRATEGIES:
            todo = [q for q in chunk if (name, q["id"]) not in done]
            if todo:
                got = await run_strategy(comp, todo, mode, 5)
                rows += [{"strategy": name, **r} for r in got]
        save(rows)
        spent = openrouter_usage() - start
        counted = sum(r["cost_usd"] for r in rows) - base
        errors = sum(1 for r in rows if r.get("error"))
        print(
            f"{min(i + CHUNK, len(items))}/{len(items)}  OpenRouter ${spent:.3f}  "
            f"counted ${counted:.3f}  errors {errors}",
            flush=True,
        )
        if max(spent, counted) >= STOP_USD:
            print("stopping at the cost ceiling", flush=True)
            break
    print(f"replay hits {replay.hits}, paid calls {replay.misses}", flush=True)
    report()


def report() -> None:
    rows = saved_rows()
    by = {name: {r["id"]: r for r in rows if r["strategy"] == name} for name, _ in STRATEGIES}
    ids = [
        i
        for i in by["fixed"]
        if i in by["neuroroute"]
        and not by["fixed"][i].get("error")
        and not by["neuroroute"][i].get("error")
    ]

    def block(sel: list[str]) -> dict:
        nr = [by["neuroroute"][i] for i in sel]
        fx = [by["fixed"][i] for i in sel]
        return {
            "n": len(sel),
            "accuracy": float(np.mean([r["correct"] for r in nr])),
            "fixed_accuracy": float(np.mean([r["correct"] for r in fx])),
            "cost_usd": float(np.mean([r["cost_usd"] for r in nr])),
            "fixed_cost_usd": float(np.mean([r["cost_usd"] for r in fx])),
            "mcnemar_p": stats.mcnemar_test([r["correct"] for r in nr], [r["correct"] for r in fx])[
                "p_value"
            ],
            "cost_saving": stats.bootstrap_saving(
                [r["cost_usd"] for r in nr], [r["cost_usd"] for r in fx]
            ),
            "large_share": float(np.mean([r["used_large"] for r in nr])),
            "escalation_rate": float(np.mean([r["escalations"] > 0 for r in nr])),
            "p50_ms": float(np.percentile([r["latency_ms"] for r in nr], 50)),
            "p95_ms": float(np.percentile([r["latency_ms"] for r in nr], 95)),
            "fixed_p95_ms": float(np.percentile([r["latency_ms"] for r in fx], 95)),
        }

    cats = {q["id"]: q["category"] for q in questions()}
    out = {
        "all": block(ids),
        "by_category": {
            c: block([i for i in ids if cats[i] == c]) for c in ("fact", "math", "doc")
        },
        "first_route": dict(Counter(by["neuroroute"][i]["route"] for i in ids).most_common()),
        "final_route": dict(Counter(by["neuroroute"][i]["final_route"] for i in ids).most_common()),
        "errors": sum(1 for r in rows if r.get("error")),
        # Each route's questions (the router's first choice), both pipelines on the same ones.
        "by_route": {
            route: block([i for i in ids if by["neuroroute"][i]["route"] == route])
            for route, _ in Counter(by["neuroroute"][i]["route"] for i in ids).most_common()
        },
    }
    text = json.dumps(out, indent=2) + "\n"
    OUT.write_text(text)
    Path("docs/thousand.json").write_text(text)  # served with /v1/benchmark
    a = out["all"]
    lo, hi = a["cost_saving"]["ci95"]
    print(
        f"\n{a['n']} questions: NeuroRoute {a['accuracy']:.1%} vs fixed {a['fixed_accuracy']:.1%} "
        f"(McNemar p {a['mcnemar_p']:.4f}); model cost {a['cost_saving']['saving_pct']:.1f}% lower "
        f"(95% CI {lo:.0f} to {hi:.0f})"
    )
    for c, b in out["by_category"].items():
        print(
            f"  {c:5s} n={b['n']:4d}  {b['accuracy']:.1%} vs {b['fixed_accuracy']:.1%} "
            f"(p {b['mcnemar_p']:.3f})  saving {b['cost_saving']['saving_pct']:.1f}%"
        )
    print("first route:", out["first_route"])
    print("final route:", out["final_route"])
    print(
        f"large {a['large_share']:.1%}  escalated {a['escalation_rate']:.1%}  "
        f"p50 {a['p50_ms']:.0f} ms  "
        f"p95 {a['p95_ms']:.0f} vs {a['fixed_p95_ms']:.0f} ms  errors {out['errors']}"
    )


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "preview"
    if what == "report":
        report()
    else:
        asyncio.run(preview() if what == "preview" else run())
