"""neuroroute-eval: the whole evaluation protocol, one command per step.

build-dataset -> index -> oracle -> summary -> train -> calibrate -> tune
-> benchmark (test split, once) -> chaos
"""

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import typer

from neuroroute.confidence import Calibrator
from neuroroute.eval import data as dataset
from neuroroute.eval import report, stats
from neuroroute.eval.harness import (
    ORACLE,
    CachedWebSearch,
    oracle_strategy,
    oracle_table,
    run_oracle,
    run_strategy,
)
from neuroroute.eval.train import cost_matrix, simulate_policy, train_all
from neuroroute.logs import configure_logging
from neuroroute.providers.replay import ReplayCache
from neuroroute.router.features import FeatureBuilder
from neuroroute.router.model import LearnedRouter, RouterBundle
from neuroroute.routes import plan_for_route
from neuroroute.settings import get_settings
from neuroroute.tools.retrieval import Embedder
from neuroroute.tools.web import WebSearch
from neuroroute.trace import Trace
from neuroroute.wiring import build

# Windows consoles default to cp1252, which cannot print τ or →.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(no_args_is_help=True, help=__doc__)
REPLAY = Path("data/replay.sqlite")
# The date web prompts call "today" during eval. Written on first use and kept, so every
# command (oracle, benchmark, ...) builds the same prompts and replays the same calls.
EVAL_DATE = Path("data/eval_date.txt")
KNN_PATH = Path("models/knn_router.joblib")

# One event loop for the whole command. HTTP clients bind their connection pools to the loop
# they first run on, so several _run() calls on the same clients would break.
_LOOP = asyncio.new_event_loop()


def _run(coro):
    return _LOOP.run_until_complete(coro)


def _eval_date() -> date:
    s = get_settings()
    if s.answer_date:
        return s.answer_date
    if EVAL_DATE.exists():
        return date.fromisoformat(EVAL_DATE.read_text().strip())
    today = date.today()
    EVAL_DATE.parent.mkdir(parents=True, exist_ok=True)
    EVAL_DATE.write_text(today.isoformat() + "\n")
    typer.echo(f"Eval date pinned to {today} in {EVAL_DATE}")
    return today


def _components(**kw):
    s = get_settings()
    replay = ReplayCache(REPLAY)
    web = CachedWebSearch(WebSearch(s.tavily_api_key.get_secret_value()), replay)
    comps = build(s, for_eval=True, replay=replay, web=web, today=_eval_date(), **kw)
    return _run(comps), replay


def _progress(total: int):
    n = {"i": 0}

    def tick(_row):
        n["i"] += 1
        if n["i"] % 10 == 0 or n["i"] == total:
            typer.echo(f"  {n['i']}/{total}")

    return tick


@app.callback()
def _setup():
    configure_logging("WARNING")


@app.command("build-dataset")
def build_dataset(seed: int = 42):
    """Download TriviaQA, GSM8K and SQuAD; merge your current-events and audio files; split."""
    counts = dataset.build(seed)
    for k, v in sorted(counts.items()):
        typer.echo(f"{k:28s} {v}")
    typer.echo(f"wrote {dataset.QUERIES} and {dataset.PASSAGES}")


@app.command()
def build_fresh(seed: int = 2026):
    """Add a second, untouched test set (split "fresh") from unused dataset items plus
    data/current_events_fresh.jsonl. Re-run `index` afterwards for the new passages."""
    counts = dataset.build_fresh(seed)
    for k, v in sorted(counts.items()):
        typer.echo(f"{k:28s} {v}")
    typer.echo(f"appended to {dataset.QUERIES} and {dataset.PASSAGES}; now run `index`")


@app.command()
def index(recreate: bool = True):
    """Embed SQuAD passages and load them into Qdrant."""
    from neuroroute.config import load_config
    from neuroroute.tools.retrieval import Retriever

    s = get_settings()
    cfg = load_config(s.config_dir)
    passages = dataset.read_jsonl(dataset.PASSAGES)
    r = Retriever(
        s.qdrant_url, cfg.routing.retrieval.collection, Embedder(cfg.routing.retrieval.embed_model)
    )

    async def go():
        await r.ensure_collection(recreate=recreate)
        return await r.upsert(passages)

    typer.echo(f"indexed {_run(go())} passages into {cfg.routing.retrieval.collection}")


@app.command()
def oracle(
    split: str = typer.Option("all", help="train | val | test | all"),
    concurrency: int = 4,
    limit: int = 0,
):
    """Every query through every route. Resumable: finished (query, route) pairs are skipped
    and failed ones are retried. No fallback: each label comes from the route's own model."""
    comp, replay = _components(fallback=False)
    items = dataset.load_queries(None if split == "all" else split)
    if limit:
        items = items[:limit]
    total = len(items) * len(comp.cfg.route_names)
    typer.echo(f"oracle: {len(items)} queries x {len(comp.cfg.route_names)} routes")
    rows = _run(run_oracle(comp, items, concurrency, _progress(total)))
    typer.echo(f"{len(rows)} rows in {ORACLE}; replay hits {replay.hits}, misses {replay.misses}")


@app.command()
def rescore():
    """Re-score saved oracle answers with the current scorers. No model calls."""
    from neuroroute.eval.harness import rescore_oracle

    changed, total = rescore_oracle()
    typer.echo(f"rescored {total} oracle rows; {changed} changed")


@app.command()
def summary():
    """Accuracy, cost and latency per route and category, from the oracle run."""
    rows = dataset.read_jsonl(ORACLE)
    if not rows:
        raise typer.Exit("no oracle rows yet")
    agg: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        agg[r["route"]][r["category"]].append(r)
    cats = sorted({r["category"] for r in rows})
    typer.echo(
        f"{'route':12s} " + " ".join(f"{c:>9s}" for c in cats) + "   avg $/query   p50 ms  errors"
    )
    for route, by_cat in agg.items():
        allr = [x for v in by_cat.values() for x in v]
        accs = " ".join(
            f"{100 * np.mean([x['correct'] for x in by_cat.get(c, [])] or [0]):8.0f}%" for c in cats
        )
        typer.echo(
            f"{route:12s} {accs}   {np.mean([x['cost_usd'] for x in allr]):.6f}"
            f"   {np.percentile([x['latency_ms'] for x in allr], 50):7.0f}"
            f"  {sum(1 for x in allr if x.get('error'))}"
        )
    errs = sum(1 for r in rows if r.get("error"))
    typer.echo(f"\n{len(rows)} cells, {errs} with errors")


@app.command()
def train():
    """Fit per-route classifiers (logistic regression, XGBoost, kNN); keep the best on
    validation as router_v1.joblib, and the kNN one as the baseline."""
    comp, _ = _components()
    cfg = comp.cfg
    routes = cfg.route_names
    table = oracle_table(dataset.read_jsonl(ORACLE))
    tr, va = dataset.load_queries("train"), dataset.load_queries("val")
    feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
    bundles, (_, _, Xva, Yva) = train_all(tr, va, table, routes, feats)
    Cva = cost_matrix(va, table, routes)
    for kind, b in bundles.items():
        sim = simulate_policy(b.predict_matrix(Xva), Yva, Cva, routes, cfg.routing.router.tau)
        b.metrics["validation"]["policy_at_tau"] = sim
        typer.echo(
            f"{kind:8s} mean Brier {b.metrics['validation']['mean_brier']:.4f}  "
            f"router-only acc {100 * sim['accuracy']:.1f}%  "
            f"avg ${sim['avg_cost_usd']:.6f}"
        )
    winner = min(
        ("logreg", "xgboost"), key=lambda k: bundles[k].metrics["validation"]["mean_brier"]
    )
    path = Path(cfg.routing.router.path)
    bundles[winner].save(path)
    bundles["knn"].save(KNN_PATH)
    path.with_suffix(".metrics.json").write_text(
        json.dumps({k: b.metrics for k, b in bundles.items()} | {"winner": winner}, indent=2)
    )
    typer.echo(f"saved {winner} router to {path}, kNN baseline to {KNN_PATH}")


@app.command()
def calibrate():
    """Fit the isotonic calibrator on validation, through the same scoring code the API uses."""
    comp, _ = _components()
    cfg = comp.cfg
    ex, scorer = comp.engine.executor, comp.engine.scorer
    scorer.calibrator = Calibrator(None)  # raw scores while fitting
    va = [q for q in dataset.load_queries("val") if q.get("input") != "audio"]
    router = comp.engine.router
    from neuroroute.eval.scorers import score

    async def go():
        sem = asyncio.Semaphore(4)
        out = []

        async def one(item, route):
            async with sem:
                plan = plan_for_route(cfg, route)
                n = cfg.routing.confidence.samples.get(plan.tier, 1)
                trace = Trace(query=item["query"], mode="calibrate")
                att = await ex.run(plan, item["query"], trace, samples=n)
                probs = await router.predict(item["query"])
                conf = await scorer.score(item["query"], att, probs.get(route), trace)
                out.append((conf.raw, score(item["category"], att.answer, item["gold"])["correct"]))

        await asyncio.gather(*[one(it, r) for it in va for r in cfg.route_names])
        return out

    pairs = _run(go())
    raw, y = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs], float)
    cal = Calibrator().fit(raw, y)
    cal.save(cfg.routing.confidence.calibrator_path)
    before = stats.expected_calibration_error(raw.tolist(), y.astype(bool).tolist())["ece"]
    after = stats.expected_calibration_error([cal(r) for r in raw], y.astype(bool).tolist())["ece"]
    typer.echo(
        f"calibrated on {len(pairs)} (query, route) pairs: ECE {before:.3f} -> "
        f"{after:.3f} (in-sample); saved {cfg.routing.confidence.calibrator_path}"
    )


@app.command()
def tune(write_config: bool = True):
    """Pick τ on validation: the cheapest τ whose accuracy is within 1 point of the fixed
    pipeline. Writes it into config/routing.yaml."""
    taus = [round(t, 2) for t in np.arange(0.30, 0.96, 0.05)]
    comp, _ = _components()
    va = dataset.load_queries("val")
    fixed = stats.summarize(_run(run_strategy(comp, va, "fixed")))
    typer.echo(
        f"fixed pipeline on val: acc {100 * fixed['accuracy']:.1f}%  ${fixed['avg_cost_usd']:.6f}"
    )
    best = None
    for tau in taus:
        comp.engine.tau = tau
        s = stats.summarize(_run(run_strategy(comp, va, "auto")))
        ok = s["accuracy"] >= fixed["accuracy"] - 0.01
        typer.echo(
            f"τ={tau:.2f}  acc {100 * s['accuracy']:.1f}%  ${s['avg_cost_usd']:.6f}"
            f"  {'ok' if ok else ''}"
        )
        if ok and (best is None or s["avg_cost_usd"] < best[1]["avg_cost_usd"]):
            best = (tau, s)
    if best is None:
        best = (max(taus), None)
        typer.echo("no τ reached the fixed pipeline's accuracy; using the highest τ")
    typer.echo(f"chosen τ = {best[0]:.2f}")
    if write_config:
        p = get_settings().config_dir / "routing.yaml"
        txt = p.read_text(encoding="utf-8")
        p.write_text(
            re.sub(r"(\n\s+tau:\s*)[0-9.]+", rf"\g<1>{best[0]:.2f}", txt, count=1), encoding="utf-8"
        )
        typer.echo(f"wrote tau into {p}")


@app.command()
def benchmark(
    concurrency: int = 4,
    sweep: bool = True,
    split: str = typer.Option("test", help="test | fresh (the untouched second test set)"),
):
    """Run every strategy once on a held-out split, then significance tests and figures."""
    comp, replay = _components()
    cfg = comp.cfg
    test = dataset.load_queries(split)
    n = len(test)
    tau = comp.engine.tau
    runs: dict[str, list[dict]] = {}

    def run(name: str, mode: str):
        typer.echo(f"{name}: {n} queries")
        runs[name] = _run(run_strategy(comp, test, mode, concurrency, _progress(n)))

    run("always_small", "small")
    run("fixed", "fixed")
    run("neuroroute", "auto")
    comp.engine.escalate = False
    run("neuroroute_no_escalation", "auto")
    if KNN_PATH.exists():
        feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
        comp.engine.router = LearnedRouter(RouterBundle.load(KNN_PATH), feats)
        run("knn", "auto")
    table = oracle_table(dataset.read_jsonl(ORACLE))
    runs["oracle"] = oracle_strategy(test, table, cfg.route_names)

    sweep_rows = []
    if sweep:
        comp2, _ = _components()
        for t in [round(x, 2) for x in np.arange(0.30, 0.96, 0.05)]:
            comp2.engine.tau = t
            s = stats.summarize(_run(run_strategy(comp2, test, "auto", concurrency)))
            sweep_rows.append({"tau": t, **s})
            typer.echo(
                f"  sweep τ={t:.2f}: acc {100 * s['accuracy']:.1f}% ${s['avg_cost_usd']:.6f}"
            )

    summ = {k: stats.summarize(v) for k, v in runs.items()}
    nr, fx = runs["neuroroute"], runs["fixed"]
    by_id = {r["id"]: r for r in fx}
    paired = [(r, by_id[r["id"]]) for r in nr if r["id"] in by_id]
    sig = {
        "mcnemar": stats.mcnemar_test(
            [a["correct"] for a, _ in paired], [b["correct"] for _, b in paired]
        ),
        "cost_saving": stats.bootstrap_saving(
            [a["cost_usd"] for a, _ in paired], [b["cost_usd"] for _, b in paired]
        ),
        "p95_latency": stats.bootstrap_relative(
            [a["latency_ms"] for a, _ in paired], [b["latency_ms"] for _, b in paired], 95
        ),
    }
    with_conf = [r for r in nr if r.get("confidence") is not None]
    calib = stats.expected_calibration_error(
        [r["confidence"] for r in with_conf], [r["correct"] for r in with_conf]
    )
    mix = Counter(r.get("final_route") for r in nr)
    d_acc = 100 * (summ["neuroroute"]["accuracy"] - summ["fixed"]["accuracy"])
    same = sig["mcnemar"]["p_value"] >= 0.05
    save, lat = sig["cost_saving"]["saving_pct"], sig["p95_latency"]["reduction_pct"]
    cost_txt = f"cut cost by {save:.0f}%" if save >= 0 else f"raised cost by {-save:.0f}%"
    lat_txt = f"p95 latency by {lat:.0f}%" if lat >= 0 else f"raised p95 latency by {-lat:.0f}%"
    if save >= 0 and lat < 0:
        lat_txt = "but " + lat_txt
    elif save >= 0:
        lat_txt = "and " + lat_txt
    else:
        lat_txt = ("and " if lat < 0 else "and cut ") + lat_txt.replace("raised ", "")
    headline = (
        f"At accuracy {'statistically indistinguishable from' if same else 'different from'} "
        f"the fixed pipeline ({d_acc:+.1f} points, McNemar p = {sig['mcnemar']['p_value']:.2f}), "
        f"NeuroRoute {cost_txt} {lat_txt}."
    )
    results = {
        "date": date.today().isoformat(),
        "answer_date": _eval_date().isoformat(),
        "n_test": n,
        "split": split,
        "tau": tau,
        "accept": cfg.routing.confidence.accept,
        "headline": headline,
        "strategies": summ,
        "significance": sig,
        "calibration": calib,
        "route_mix": {k or "none": v / len(nr) for k, v in mix.most_common()},
        "sweep": sweep_rows,
        "models": {k: v.id for k, v in cfg.models.models.items()},
        "replay": {"hits": replay.hits, "misses": replay.misses},
    }
    label = "fresh test split" if split == "fresh" else "test split"
    report.plot_cost_accuracy(sweep_rows, summ, report.FIG / "cost_accuracy.png", label)
    report.plot_reliability(calib["bins"], calib["ece"], report.FIG / "reliability.png", label)
    report.write(results)
    dataset.write_jsonl(
        Path("data/benchmark_rows.jsonl"),
        [{"strategy": k, **r} for k, v in runs.items() for r in v],
    )
    typer.echo("\n" + headline)
    typer.echo("wrote docs/results.md, docs/results.json and docs/figures/")


@app.command()
def chaos(n: int = 5, tier: str = "large"):
    """Block a model tier and check that the fallback appears in every trace."""
    s = get_settings()
    s.chaos_block_tiers = [tier]
    comp, _ = _components()
    items = [q for q in dataset.load_queries("test") if q.get("input") != "audio"][:n]
    rows = _run(run_strategy(comp, items, "large"))
    ok = sum(1 for r in rows if r.get("fallback") and not r.get("error"))
    for r in rows:
        typer.echo(f"{r['id']:22s} fallback={r.get('fallback')} error={r.get('error')}")
    typer.echo(f"{ok}/{len(rows)} requests answered through the fallback provider")
    if ok < len(rows):
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
