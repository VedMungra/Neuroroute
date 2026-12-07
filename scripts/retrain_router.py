"""Retrain the router with the askers' Right/Wrong verdicts, and keep it only if it is no
worse on held-out questions.

    # 1. export the verdicts from the server (admin token from .env)
    curl -s -H "X-Admin-Token: $ADMIN_TOKEN" https://<host>/v1/feedback > feedback.json
    # 2. retrain and compare (no model calls)
    uv run python scripts/retrain_router.py --feedback feedback.json
    # 3. if it says KEEP, write it as the next router version and point the config at it
    uv run python scripts/retrain_router.py --feedback feedback.json --promote

A verdict on a routed text answer says "question q on route r was right (or wrong)": a
label for route r only. They join the practice questions (practice splits plus the easy
set, with every route's label from the oracle run); each route's model learns from the rows
labelled for it. Both routers are then compared on the held-out sets (test2, fresh,
easy_test) from stored answers, router-only, with the live cost-aware policy. The new one is
kept only if its accuracy is at least the current one's and its cost at most 5% higher.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from neuroroute.config import load_config
from neuroroute.eval import data as dataset
from neuroroute.eval.train import fit_router_partial, label_matrix
from neuroroute.router.features import FeatureBuilder
from neuroroute.router.model import RouterBundle
from neuroroute.router.policy import choose_route
from neuroroute.tools.retrieval import Embedder

HELD_OUT = ("test2", "fresh", "easy_test")
COST_SLACK = 1.05


def oracle_table() -> dict:
    t: dict = defaultdict(dict)
    for line in Path("data/oracle.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if not r.get("error"):
                t[r["id"]][r["route"]] = r
    return t


def feedback_labels(rows: list[dict], routes: list[str]) -> list[dict]:
    """Usable labels, newest verdict per (question, route) winning."""
    seen: dict[tuple[str, str], dict] = {}
    for r in rows:  # the export is newest first
        lab = r.get("router_label")
        if lab and lab["route"] in routes:
            seen.setdefault((lab["query"].strip().lower(), lab["route"]), lab)
    return list(seen.values())


def decide(current: dict, candidate: dict) -> tuple[bool, str]:
    """Keep the candidate only if it is at least as accurate and at most 5% dearer."""
    if candidate["accuracy"] < current["accuracy"]:
        return False, "less accurate on held-out questions"
    if candidate["model_usd"] > current["model_usd"] * COST_SLACK:
        return False, "more than 5% dearer on held-out questions"
    return True, "at least as accurate, and not dearer by more than 5%"


def evaluate(bundle: RouterBundle, feats, table, cfg) -> dict:
    routes, tau = cfg.route_names, cfg.routing.router.tau
    costs = {
        r: (cfg.routing.routes[r].usd or 0.0)
        + (cfg.routing.web.usd_per_search if cfg.routing.routes[r].tool == "web" else 0.0)
        for r in routes
    }
    acc, cost, n = [], [], 0
    for split in HELD_OUT:
        items = [
            q for q in dataset.load_queries(split) if len(table.get(q["id"], {})) == len(routes)
        ]
        if not items:
            continue
        P = bundle.predict_matrix(feats.build([q["query"] for q in items]))
        for q, p in zip(items, P, strict=True):
            r, _ = choose_route(dict(zip(routes, p, strict=True)), routes, tau, costs=costs)
            acc.append(table[q["id"]][r]["correct"])
            cost.append(table[q["id"]][r]["cost_usd"])
        n += len(items)
    return {"n": n, "accuracy": float(np.mean(acc)), "model_usd": float(np.mean(cost))}


def promote(bundle: RouterBundle, report: dict) -> Path:
    """Write the next router version, point the config at it, record its hash."""
    taken = [
        int(m.group(1))
        for p in Path("models").glob("router_v*.joblib")
        if (m := re.fullmatch(r"router_v(\d+)\.joblib", p.name))
    ]
    path = Path(f"models/router_v{max(taken, default=0) + 1}.joblib")
    bundle.metrics = report
    bundle.save(path)
    path.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2))
    cfg = Path("config/routing.yaml")
    txt = cfg.read_text(encoding="utf-8")
    txt = re.sub(
        r"(\n  path: )models/router_v\d+\.joblib", rf"\g<1>{path.as_posix()}", txt, count=1
    )
    cfg.write_text(txt, encoding="utf-8", newline="\n")
    import hashlib

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Path("models/frozen.sha256").open("a", encoding="utf-8", newline="\n") as f:
        f.write(f"{digest}  {path.as_posix()}\n")
    gi = Path(".gitignore")
    if f"!{path.as_posix()}" not in gi.read_text(encoding="utf-8"):
        with gi.open("a", encoding="utf-8", newline="\n") as f:
            f.write(f"!{path.as_posix()}\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--feedback", required=True, help="JSON from GET /v1/feedback")
    ap.add_argument("--promote", action="store_true", help="write the new router if kept")
    args = ap.parse_args()

    cfg = load_config("config")
    routes = cfg.route_names
    rows = json.loads(Path(args.feedback).read_text(encoding="utf-8"))
    labels = feedback_labels(rows, routes)
    print(f"{len(rows)} verdicts, {len(labels)} usable router labels")
    if not labels:
        print("nothing to learn from: keeping the current router")
        return

    feats = FeatureBuilder(Embedder(cfg.routing.retrieval.embed_model))
    table = oracle_table()
    pool = [
        q
        for q in dataset.load_queries("dev+") + dataset.load_queries("easy")
        if q.get("input") != "audio"
    ]
    X = feats.build([q["query"] for q in pool])
    Y = label_matrix(pool, table, routes)
    Xf = feats.build([lab["query"] for lab in labels], [lab["is_audio"] for lab in labels])
    Yf = np.full((len(labels), len(routes)), np.nan)
    for i, lab in enumerate(labels):
        Yf[i, routes.index(lab["route"])] = 1.0 if lab["correct"] else 0.0
    candidate = fit_router_partial(
        "extratrees", np.vstack([X, Xf]), np.vstack([Y, Yf]), routes, feats.uses_embedding
    )

    current = RouterBundle.load(Path(cfg.routing.router.path))
    cur, cand = evaluate(current, feats, table, cfg), evaluate(candidate, feats, table, cfg)
    keep, why = decide(cur, cand)
    print(f"held-out ({cur['n']} questions), router-only, cost-aware policy:")
    print(
        f"  current   {cfg.routing.router.path}: acc {cur['accuracy']:.1%}  ${cur['model_usd']:.6f}"
    )
    print(
        f"  candidate (+{len(labels)} labels): acc {cand['accuracy']:.1%}  ${cand['model_usd']:.6f}"
    )
    print(("KEEP: " if keep else "DISCARD: ") + why)
    if keep and args.promote:
        report = {
            "pool": "dev+, easy and user feedback",
            "feedback_labels": len(labels),
            "held_out": {"current": cur, "candidate": cand},
        }
        path = promote(candidate, report)
        print(f"wrote {path}; config/routing.yaml, models/frozen.sha256 and .gitignore updated")
        print("commit them and redeploy (bash deploy/up.sh) to put it live")


if __name__ == "__main__":
    main()
