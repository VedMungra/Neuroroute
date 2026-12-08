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
def build_more(
    split: str = typer.Option(..., help="dev2 (more practice questions) | test2 (new held-out)"),
    fact: int = 0,
    math: int = 0,
    doc: int = 0,
    seed: int = 2027,
):
    """Append a split of TriviaQA, GSM8K and SQuAD items that no earlier split used; new SQuAD
    passages go to passages.jsonl (re-run `index`). No model calls."""
    counts = dataset.build_more(split, {"fact": fact, "math": math, "doc": doc}, seed)
    for k, v in sorted(counts.items()):
        typer.echo(f"{k:28s} {v}")
    typer.echo(f"appended to {dataset.QUERIES} and {dataset.PASSAGES}; now run `index`")


@app.command()
def index(recreate: bool = True):
    """Embed SQuAD passages and load them into Qdrant."""
    from neuroroute.tools.load_index import load_index

    n = _run(load_index(dataset.PASSAGES, recreate))
    typer.echo(f"indexed {n} passages from {dataset.PASSAGES}")


@app.command()
def oracle(
    split: str = typer.Option(
        "all", help="train | val | test | dev | fresh | dev2 | test2 | dev+ | all"
    ),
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


CV_JSON = Path("data/cv.json")
OOF_PATH = Path("data/router_oof.jsonl")


@app.command()
def cv(k: int = 5, write_config: bool = True):
    """K-fold cross-validation of the router on all development questions (the first build's
    train, val and test splits; never the fresh split). Chooses the router kind with the
    lowest out-of-fold Brier score and τ = the cheapest whose accuracy stays within 1 point of
    the fixed pipeline; full checks then run only when no route reaches τ (skip_above = τ).
    Saves out-of-fold probabilities for `calibrate --pool dev` and writes docs/cv.md."""
    from neuroroute.eval.train import assign_folds, label_matrix, oof_predictions, pick_tau

    cfg = _components()[0].cfg
    routes = cfg.route_names
    dev = [q for q in dataset.load_queries("dev") if q.get("input") != "audio"]
    table = oracle_table(dataset.read_jsonl(ORACLE))
    missing = [q["id"] for q in dev if len(table.get(q["id"], {})) < len(routes)]
    if missing:
        raise typer.Exit(f"{len(missing)} dev questions lack oracle rows; run `oracle` first")
    feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
    X = feats.build([q["query"] for q in dev])
    Ylab = label_matrix(dev, table, routes)  # majority-of-samples labels, as `train` uses
    Y1 = label_matrix(dev, table, routes, "correct")  # one answer: what the fast path returns
    C = cost_matrix(dev, table, routes)
    fx = routes.index(cfg.routing.fixed_route)
    fixed_acc, fixed_cost = float(Y1[:, fx].mean()), float(C[:, fx].mean())
    folds = assign_folds(dev, k)
    taus = [round(t, 2) for t in np.arange(0.30, 0.96, 0.05)]
    rows, oof = {}, {}
    for kind in ("logreg", "xgboost", "knn"):
        P = oof_predictions(kind, X, Ylab, folds, routes)
        brier = float(np.mean((P - Y1) ** 2))
        tau, sim, curve = pick_tau(P, Y1, C, routes, fixed_acc, taus)
        unsure = float(np.mean(P.max(axis=1) < tau))
        rows[kind] = {"brier": brier, "tau": tau, **sim, "unsure_rate": unsure, "curve": curve}
        oof[kind] = P
        typer.echo(
            f"{kind:8s} out-of-fold Brier {brier:.4f} | τ {tau:.2f}: acc "
            f"{100 * sim['accuracy']:.1f}% ${sim['avg_cost_usd']:.6f}, unsure {100 * unsure:.0f}%"
        )
    best = min(rows, key=lambda kd: rows[kd]["brier"])
    tau = rows[best]["tau"]
    typer.echo(f"fixed pipeline: acc {100 * fixed_acc:.1f}% ${fixed_cost:.6f}")
    typer.echo(f"chosen: {best}, τ {tau:.2f}")
    CV_JSON.write_text(
        json.dumps(
            {
                "k": k,
                "n": len(dev),
                "kind": best,
                "tau": tau,
                "fixed": {"accuracy": fixed_acc, "avg_cost_usd": fixed_cost},
                "routers": {
                    kd: {x: v for x, v in r.items() if x != "curve"} for kd, r in rows.items()
                },
            },
            indent=2,
        )
    )
    dataset.write_jsonl(
        OOF_PATH,
        [
            {"id": q["id"], "probs": dict(zip(routes, map(float, p), strict=True))}
            for q, p in zip(dev, oof[best], strict=True)
        ],
    )
    lines = [
        "# Router cross-validation",
        "",
        f"{k}-fold cross-validation on the {len(dev)} development questions (first build's train, "
        "validation and test splits; the fresh test split is not used). Accuracy is one answer "
        "from the chosen route, looked up in the oracle run; no model calls.",
        "",
        f"Fixed pipeline on the same questions: {100 * fixed_acc:.1f}% at "
        f"${fixed_cost:.6f} per query.",
        "",
        "| Router | Out-of-fold Brier | τ | Accuracy | Avg cost per query | No route ≥ τ |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for kd, r in rows.items():
        mark = " (chosen)" if kd == best else ""
        lines.append(
            f"| {kd}{mark} | {r['brier']:.4f} | {r['tau']:.2f} | {100 * r['accuracy']:.1f}% | "
            f"${r['avg_cost_usd']:.6f} | {100 * r['unsure_rate']:.0f}% |"
        )
    lines += [
        "",
        "Rule: lowest Brier picks the router; τ is the cheapest value whose accuracy stays within "
        "1 point of the fixed pipeline. Full checks (samples, verifier, escalation) run only "
        "when no route reaches τ.",
    ]
    (Path("docs") / "cv.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if write_config:
        p = get_settings().config_dir / "routing.yaml"
        txt = p.read_text(encoding="utf-8")
        txt = re.sub(r"(\n\s+tau:\s*)[0-9.]+", rf"\g<1>{tau:.2f}", txt, count=1)
        txt = re.sub(r"(\n\s+skip_above:\s*)[0-9.]+", rf"\g<1>{tau:.2f}", txt, count=1)
        p.write_text(txt, encoding="utf-8")
        typer.echo(f"wrote tau = skip_above = {tau:.2f} into {p}")
    typer.echo(f"wrote {CV_JSON}, {OOF_PATH} and docs/cv.md")


COMPARE_JSON = Path("data/compare_routers.json")
COMPARE_MD = Path("docs/practice-1000.md")


@app.command()
def compare_routers(
    train_pool: str = typer.Option("dev+", help="questions the retrained routers learn from"),
    test_split: str = typer.Option("test2", help="held-out questions none of the routers saw"),
):
    """Router-only comparison on a held-out split, from stored oracle answers; no model calls.

    Fixed before any test2 answer existed: (1) the frozen router, trained on the 310 original
    practice questions; (2) the same kind (kNN, k = 10, all features) retrained on the larger
    pool; (3) the kind with the lowest 5-fold out-of-fold Brier score on the larger pool among
    knn, knn_emb and extratrees, retrained on the whole pool. A retrained router replaces the
    frozen one only if it is more accurate on the held-out split with McNemar p < 0.05."""
    from neuroroute.config import load_config
    from neuroroute.eval.train import assign_folds, fit_router, label_matrix, oof_predictions
    from neuroroute.router.policy import choose_route

    cfg = load_config(get_settings().config_dir)
    routes, tau = cfg.route_names, cfg.routing.router.tau
    train = [q for q in dataset.load_queries(train_pool) if q.get("input") != "audio"]
    test = [q for q in dataset.load_queries(test_split) if q.get("input") != "audio"]
    table = oracle_table(dataset.read_jsonl(ORACLE))
    missing = [q["id"] for q in train + test if len(table.get(q["id"], {})) < len(routes)]
    if missing:
        raise typer.Exit(f"{len(missing)} questions lack oracle rows; run `oracle` on them first")
    feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
    Xtr, Xte = feats.build([q["query"] for q in train]), feats.build([q["query"] for q in test])
    Ytr = label_matrix(train, table, routes)
    Y1tr = label_matrix(train, table, routes, "correct")
    Yte, Cte = label_matrix(test, table, routes, "correct"), cost_matrix(test, table, routes)

    folds = assign_folds(train, 5)
    briers = {}
    for kind in ("knn", "knn_emb", "extratrees"):
        P = oof_predictions(kind, Xtr, Ytr, folds, routes)
        briers[kind] = float(np.mean((P - Y1tr) ** 2))
        typer.echo(
            f"{kind:11s} out-of-fold Brier on {len(train)} practice questions: {briers[kind]:.4f}"
        )
    chosen = min(briers, key=lambda k: briers[k])

    frozen = f"Frozen router (kNN, {cfg.routing.router.path})"
    candidates = {
        frozen: RouterBundle.load(cfg.routing.router.path).predict_matrix(Xte),
        f"kNN retrained on {len(train)}": fit_router("knn", Xtr, Ytr, routes, True).predict_matrix(
            Xte
        ),
        f"CV choice ({chosen}) retrained on {len(train)}": fit_router(
            chosen, Xtr, Ytr, routes, True
        ).predict_matrix(Xte),
    }
    cats = [q["category"] for q in test]

    def score(P: np.ndarray) -> dict:
        picks = [
            routes.index(choose_route(dict(zip(routes, p, strict=True)), routes, tau)[0]) for p in P
        ]
        rows = np.arange(len(P))
        ok = Yte[rows, picks].astype(bool)
        return {
            "correct": ok.tolist(),
            "accuracy": float(ok.mean()),
            "avg_cost_usd": float(Cte[rows, picks].mean()),
            "large_rate": float(np.mean([routes[k].startswith("large") for k in picks])),
            "per_category": {
                c: float(ok[[x == c for x in cats]].mean()) for c in sorted(set(cats))
            },
        }

    results = {name: score(P) for name, P in candidates.items()}
    for name, r in results.items():
        if name != frozen:
            r["mcnemar"] = stats.mcnemar_test(r["correct"], results[frozen]["correct"])
    fx = routes.index(cfg.routing.fixed_route)
    fixed = {"accuracy": float(Yte[:, fx].mean()), "avg_cost_usd": float(Cte[:, fx].mean())}
    best = max((n for n in results if n != frozen), key=lambda n: results[n]["accuracy"])
    adopt = (
        results[best]["accuracy"] > results[frozen]["accuracy"]
        and results[best]["mcnemar"]["p_value"] < 0.05
    )
    out = {
        "train_pool": train_pool,
        "n_train": len(train),
        "test_split": test_split,
        "n_test": len(test),
        "tau": tau,
        "briers": briers,
        "chosen_kind": chosen,
        "results": results,
        "fixed_pipeline": fixed,
        "oracle_accuracy": float(Yte.max(axis=1).mean()),
        "best_retrained": best,
        "adopt": adopt,
    }
    COMPARE_JSON.write_text(json.dumps(out, indent=1), encoding="utf-8")

    lines = [
        "# More practice questions: does the router get better?",
        "",
        f"The router learns from practice questions that every route has answered. This compares "
        f"the frozen router (310 practice questions) with routers retrained on {len(train)}, on "
        f"{len(test)} new held-out questions ({test_split}) that none of them saw. Router-only "
        f"accuracy and model cost at τ = {tau:.2f}, from stored answers.",
        "",
        "The candidates and the rule were fixed before any held-out answer existed: a retrained "
        "router replaces the frozen one only if it is more accurate with McNemar p < 0.05.",
        "",
        "| Router | Accuracy | Model cost per question | Large-model share | McNemar vs frozen |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, r in results.items():
        m = r.get("mcnemar")
        pv = "–" if m is None else f"p = {m['p_value']:.3f}"
        lines.append(
            f"| {name} | {100 * r['accuracy']:.1f}% | ${r['avg_cost_usd']:.6f} | "
            f"{100 * r['large_rate']:.0f}% | {pv} |"
        )
    lines += [
        f"| Fixed pipeline (always {cfg.routing.fixed_route}) | {100 * fixed['accuracy']:.1f}% | "
        f"${fixed['avg_cost_usd']:.6f} | 100% | – |",
        "",
        f"Best possible routing on these questions (oracle): {100 * out['oracle_accuracy']:.1f}%.",
        "",
        "Per category: "
        + "; ".join(
            f"{n.split(' (')[0]}: "
            + ", ".join(f"{c} {100 * v:.0f}%" for c, v in r["per_category"].items())
            for n, r in results.items()
        )
        + ".",
        "",
        "Out-of-fold Brier score of each router kind on the larger practice pool: "
        + ", ".join(f"{k} {v:.4f}" for k, v in briers.items())
        + f"; chosen: {chosen}.",
        "",
        f"**Decision: {'adopt the retrained router' if adopt else 'keep the frozen router'}.**",
        "",
    ]
    COMPARE_MD.write_text("\n".join(lines), encoding="utf-8")
    for name, r in results.items():
        typer.echo(f"{name:45s} {100 * r['accuracy']:.1f}%  ${r['avg_cost_usd']:.6f}")
    typer.echo(f"decision: {'adopt' if adopt else 'keep the frozen router'}; wrote {COMPARE_MD}")


@app.command()
def train(
    pool: str = typer.Option(
        "train", help="train (fit on train, pick on val) | dev (all 310) | dev+ (all 1,000)"
    ),
    kind: str = typer.Option("", help="router kind for --pool dev/dev+; default: cv's choice"),
    out: str = typer.Option("", help="where to save; default: the router path in the config"),
):
    """Fit per-route classifiers. --pool train keeps the best on validation; --pool dev fits
    the kind `cv` chose on the 310 development questions; --pool dev+ fits on the 1,000 practice
    questions (dev plus dev2), as `compare-routers` validated."""
    comp, _ = _components()
    cfg = comp.cfg
    routes = cfg.route_names
    table = oracle_table(dataset.read_jsonl(ORACLE))
    if pool in ("dev", "dev+"):
        from neuroroute.eval.train import fit_router, label_matrix

        if pool == "dev":
            chosen, evidence = kind or json.loads(CV_JSON.read_text())["kind"], "cv"
            report_ = json.loads(CV_JSON.read_text())
        else:
            report_ = json.loads(COMPARE_JSON.read_text())
            chosen, evidence = kind or report_["chosen_kind"], "compare_routers"
        items = [q for q in dataset.load_queries(pool) if q.get("input") != "audio"]
        feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
        X = feats.build([q["query"] for q in items])
        Y = label_matrix(items, table, routes)
        bundle = fit_router(chosen, X, Y, routes, feats.uses_embedding)
        bundle.metrics = {"pool": pool, "n_train": len(items), evidence: report_}
        path = Path(out or cfg.routing.router.path)
        bundle.save(path)
        if pool == "dev":  # the kNN baseline the benchmark compares against
            knn = bundle if chosen == "knn" else fit_router("knn", X, Y, routes, True)
            knn.save(KNN_PATH)
        path.with_suffix(".metrics.json").write_text(json.dumps(bundle.metrics, indent=2))
        typer.echo(f"saved {chosen} router fitted on {len(items)} {pool} questions to {path}")
        return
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
def calibrate(pool: str = typer.Option("val", help="val | dev (all dev, out-of-fold router p)")):
    """Fit the isotonic calibrator through the same scoring code the API uses. With --pool dev
    the router signal is the out-of-fold probability saved by `cv`, because a router scoring
    questions it was trained on would look more certain than it is."""
    comp, _ = _components()
    cfg = comp.cfg
    ex, scorer = comp.engine.executor, comp.engine.scorer
    scorer.calibrator = Calibrator(None)  # raw scores while fitting
    va = [q for q in dataset.load_queries(pool) if q.get("input") != "audio"]
    oof = {r["id"]: r["probs"] for r in dataset.read_jsonl(OOF_PATH)} if pool == "dev" else {}
    if pool == "dev" and not oof:
        raise typer.Exit("no out-of-fold probabilities; run `cv` first")

    class _OOFRouter:
        async def predict(self, query, is_audio=False):
            return oof[current[query]]

    current = {q["query"]: q["id"] for q in va}
    router = _OOFRouter() if oof else comp.engine.router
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
    main_kind = getattr(getattr(comp.engine.router, "bundle", None), "kind", None)
    if main_kind == "knn":
        typer.echo("knn: NeuroRoute's router is kNN, so the kNN baseline is the router-only row")
    elif KNN_PATH.exists():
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
    results = {
        "date": date.today().isoformat(),
        "answer_date": _eval_date().isoformat(),
        "n_test": n,
        "split": split,
        "tau": tau,
        "accept": cfg.routing.confidence.accept,
        "strategies": summ,
        "significance": sig,
        "calibration": calib,
        "route_mix": {k or "none": v / len(nr) for k, v in mix.most_common()},
        "sweep": sweep_rows,
        "models": {k: v.id for k, v in cfg.models.models.items()},
        "replay": {"hits": replay.hits, "misses": replay.misses},
    }
    results["headline"] = headline = report.headline(results)
    rows = [{"strategy": k, **r} for k, v in runs.items() for r in v]
    results["breakdown"] = report.breakdown(rows)
    label = "fresh test split" if split == "fresh" else "test split"
    report.plot_cost_accuracy(sweep_rows, summ, report.FIG / "cost_accuracy.png", label)
    report.plot_reliability(calib["bins"], calib["ece"], report.FIG / "reliability.png", label)
    report.write(results)
    dataset.write_jsonl(BENCH_ROWS, rows)
    typer.echo("\n" + headline)
    typer.echo("wrote docs/results.md, docs/results.json and docs/figures/")


BENCH_ROWS = Path("data/benchmark_rows.jsonl")


@app.command("report")
def report_cmd():
    """Rebuild docs/results.md and results.json from the saved benchmark rows. No model calls."""
    results = json.loads((report.DOCS / "results.json").read_text(encoding="utf-8"))
    results["headline"] = report.headline(results)
    results["breakdown"] = report.breakdown(dataset.read_jsonl(BENCH_ROWS))
    report.write(results)
    typer.echo("rewrote docs/results.md and docs/results.json from data/benchmark_rows.jsonl")


@app.command()
def chaos(n: int = 5, tier: str = "large"):
    """Block a model tier and check that the fallback appears in every trace."""
    s = get_settings()
    s.chaos_block_tiers = [tier]
    comp, replay = _components()
    items = [q for q in dataset.load_queries("test") if q.get("input") != "audio"][:n]
    rows = _run(run_strategy(comp, items, tier))
    ok = sum(1 for r in rows if r.get("fallback") and not r.get("error"))
    chain = comp.cfg.models.fallbacks.get(tier, [])
    fb = " then ".join(chain) or "none"
    fb_model = ", ".join(comp.cfg.models.models[t].id for t in chain) or "none"
    lines = [
        "# Chaos test",
        "",
        f"Run on {date.today().isoformat()} with `neuroroute-eval chaos --tier {tier}`: the "
        f"`{tier}` tier ({comp.cfg.models.models[tier].id}) is blocked in the gateway, as if its "
        f"provider were down, and {len(rows)} questions are sent to the `{tier}` route. Each "
        f"must be answered by the fallback tier `{fb}` ({fb_model}) and the trace must record it.",
        "",
        f"**{ok}/{len(rows)} answered through the fallback.**",
        "",
        "| Question | Fallback in trace | Correct | Cost |",
        "| --- | --- | --- | --- |",
        *[
            f"| {r['id']} | {'yes' if r.get('fallback') else 'NO'} | "
            f"{'yes' if r.get('correct') else 'no'} | ${r.get('cost_usd', 0):.6f} |"
            for r in rows
        ],
        "",
        f"Model calls: {replay.misses} live, {replay.hits} replayed from data/replay.sqlite. "
        "The first run calls the fallback model live; reruns replay those answers, so they "
        "check the same fallback path for free.",
        "",
    ]
    Path("docs/chaos.md").write_text("\n".join(lines), encoding="utf-8")
    for r in rows:
        typer.echo(f"{r['id']:22s} fallback={r.get('fallback')} error={r.get('error')}")
    typer.echo(
        f"{ok}/{len(rows)} requests answered through the fallback provider; wrote docs/chaos.md"
    )
    if ok < len(rows):
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
