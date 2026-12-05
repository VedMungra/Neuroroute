"""Nested cross-validation over routing and escalation policies, on stored answers only.

For every fold shuffle (seeds 7, 11, 23) and outer fold: the router probabilities are out of
fold; each policy family picks its settings on the other four folds under a cost budget, and
is scored on the held-out fold. Nothing calls a model.
"""

from __future__ import annotations

import itertools
import json
import sys
from dataclasses import asdict, dataclass

import numpy as np

from sim import load

d = load("dev")
R = d.routes
I = d.idx
n = d.n
rows = np.arange(n)
WEB = I["small_web"]
SMALL_TIER = np.array([r.startswith("small") for r in R])
CHEAP = np.array([r in ("small", "small_math") for r in R])  # no retrieved context
LADDER = np.array([I["large"], I["large"], I["large_rag"], -1, -1, -1])  # small, math, rag, web
SEEDS = (7, 11, 23)


@dataclass(frozen=True)
class Cfg:
    start: str = "tau"  # "tau" or "utility"
    tau: float = 0.8
    lam: float = 0.0  # utility: accuracy points given up per $0.0001
    web_gap: float | None = None  # web only if p_web beats the best other route by this
    sc_k: int = 0  # 0 = no self-consistency step
    sc_accept: str = "unanimous"  # or "majority"
    sc_band: float = 1.01  # only picks whose router p is below this
    sc_routes: str = "small"  # "small" (all small-tier) or "cheap" (no-context small routes)
    target: str = "ladder"  # "ladder", "best_large", "large_rag"
    formula_theta: float | None = None  # escalate if (0.5 agree + 0.15 p)/0.65 < theta


def start_routes(P: np.ndarray, c: Cfg, cbar: np.ndarray) -> np.ndarray:
    Pm = P.copy()
    if c.web_gap is not None:
        others = np.delete(P, WEB, axis=1).max(1)
        Pm[P[:, WEB] - others < c.web_gap, WEB] = -np.inf
    if c.start == "tau":
        ok = Pm >= c.tau
        return np.where(ok.any(1), ok.argmax(1), Pm.argmax(1))
    return (Pm - c.lam * cbar[None, :] / 1e-4).argmax(1)


def run(P: np.ndarray, c: Cfg, cbar: np.ndarray):
    """Per-question (correct, cost, used_web, escalated, final_route)."""
    pick = start_routes(P, c, cbar)
    correct = d.corr1[rows, pick].copy()
    cost = d.C1[rows, pick].copy()
    final = pick.copy()
    esc = np.zeros(n, bool)
    if c.sc_k:
        eligible = SMALL_TIER[pick] if c.sc_routes == "small" else CHEAP[pick]
        eligible &= P[rows, pick] < c.sc_band
        if c.target == "ladder":
            tgt = LADDER[pick]
        elif c.target == "large_rag":
            tgt = np.full(n, I["large_rag"])
        else:
            tgt = np.where(P[:, I["large"]] > P[:, I["large_rag"]], I["large"], I["large_rag"])
        if c.sc_k == 2:
            agree = d.agree2[rows, pick] == 1.0
            cost_s = d.C2[rows, pick]
            kept = d.corr1[rows, pick]
        else:
            a3 = d.agree3[rows, pick]
            agree = a3 == 1.0 if c.sc_accept == "unanimous" else a3 >= 2 / 3 - 1e-9
            if c.formula_theta is not None:
                raw = (0.5 * a3 + 0.15 * P[rows, pick]) / 0.65
                agree = raw >= c.formula_theta
            cost_s = d.C3[rows, pick]
            kept = d.corr3[rows, pick]
        go = eligible & ~agree & (tgt >= 0)
        stay = eligible & ~go
        cost = np.where(eligible, cost_s, cost)
        correct = np.where(stay, kept, correct)
        t = np.where(go, tgt, 0)
        correct = np.where(go, d.corr1[rows, t], correct)
        cost = np.where(go, cost + d.C1[rows, t], cost)
        final = np.where(go, tgt, final)
        esc = go
    used_web = (pick == WEB) | (final == WEB)
    return correct, cost, used_web, esc, final


def grid() -> list[Cfg]:
    out = []
    taus = (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.01)
    lams = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)
    gaps = (None, -0.1, 0.0, 0.1, 0.2, 0.3)
    starts = [dict(start="tau", tau=t) for t in taus] + [dict(start="utility", lam=l) for l in lams]
    sc = [dict()]
    for k, acc in ((2, "unanimous"), (3, "unanimous"), (3, "majority")):
        for band, routes, target in itertools.product(
            (0.8, 0.9, 1.01), ("small", "cheap"), ("ladder", "best_large", "large_rag")
        ):
            sc.append(dict(sc_k=k, sc_accept=acc, sc_band=band, sc_routes=routes, target=target))
    for theta in (0.5, 0.6, 0.7, 0.8, 0.9):  # the current weighted formula, without a verifier
        for band, target in itertools.product((0.8, 1.01), ("ladder", "best_large")):
            sc.append(dict(sc_k=3, sc_band=band, target=target, formula_theta=theta))
    for s, g, x in itertools.product(starts, gaps, sc):
        out.append(Cfg(**s, web_gap=g, **x))
    return out


def family(c: Cfg) -> str:
    if c.formula_theta is not None:
        return "weighted formula (agreement + router p)"
    if c.sc_k:
        return "self-consistency cascade"
    if c.start == "utility":
        return "utility routing"
    return "router threshold"


def main(budget_name: str, web_cap: float | None):
    cfgs = grid()
    print(len(cfgs), "configurations", flush=True)
    fams = sorted({family(c) for c in cfgs}) + ["all families"]
    report = {}
    per_seed = {f: [] for f in fams}
    chosen = {f: [] for f in fams}
    base_seed = []
    for seed in SEEDS:
        P = d.extra[f"P_oof_{seed}"]
        folds = d.extra[f"folds_{seed}"]
        # all configs once on all questions, then select by fold
        cbar = d.C1.mean(0)
        res = [run(P, c, cbar) for c in cfgs]
        corr = np.stack([r[0] for r in res])
        cost = np.stack([r[1] for r in res])
        web = np.stack([r[2] for r in res])
        base = run(P, Cfg(), cbar)
        outer = {f: (np.zeros(n), np.zeros(n), np.zeros(n, bool)) for f in fams}
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            if budget_name == "v2":
                B = base[1][tr].mean()
            elif budget_name == "fixed":
                B = d.C1[tr, I["large_rag"]].mean()
            else:
                B = np.inf
            acc_tr = corr[:, tr].mean(1)
            cost_tr = cost[:, tr].mean(1)
            web_tr = web[:, tr].mean(1)
            feasible = cost_tr <= B + 1e-12
            if web_cap is not None:
                feasible &= web_tr <= web_cap
            for fam in fams:
                mask = feasible & np.array([fam == "all families" or family(c) == fam for c in cfgs])
                if not mask.any():
                    continue
                score = np.where(mask, acc_tr - 1e-3 * cost_tr / 1e-4, -np.inf)  # ties: cheaper
                k = int(score.argmax())
                chosen[fam].append(asdict(cfgs[k]))
                outer[fam][0][te] = corr[k, te]
                outer[fam][1][te] = cost[k, te]
                outer[fam][2][te] = web[k, te]
        for fam in fams:
            c_, k_, w_ = outer[fam]
            per_seed[fam].append((c_.mean(), k_.mean(), w_.mean(), c_))
        base_seed.append((base[0].mean(), base[1].mean(), base[2].mean(), base[0]))
    print(f"\n== budget: {budget_name}, web cap: {web_cap}")
    b = np.array([x[:3] for x in base_seed]).mean(0)
    print(f"  {'v2 router only (tau 0.8)':42s} acc {b[0]:.4f} cost {b[1]*1e6:6.1f} web {b[2]:.3f}")
    fx = (d.corr1[:, I["large_rag"]].mean(), d.C1[:, I["large_rag"]].mean())
    print(f"  {'fixed (large + documents)':42s} acc {fx[0]:.4f} cost {fx[1]*1e6:6.1f} web 0.000")
    for fam in fams:
        if not per_seed[fam]:
            continue
        a = np.array([x[:3] for x in per_seed[fam]]).mean(0)
        # paired difference vs v2 router-only, per question, averaged over seeds
        diff = np.mean([x[3] - y[3] for x, y in zip(per_seed[fam], base_seed)], axis=0)
        se = diff.std(ddof=1) / np.sqrt(n)
        print(f"  {fam:42s} acc {a[0]:.4f} cost {a[1]*1e6:6.1f} web {a[2]:.3f}  vs v2 {diff.mean()*100:+.2f} pts (se {se*100:.2f})")
        report[fam] = dict(acc=a[0], cost=a[1], web=a[2], gain=diff.mean(), se=se, chosen=chosen[fam])
    return report


if __name__ == "__main__":
    out = {}
    for budget, cap in (("v2", None), ("fixed", None), ("none", None), ("fixed", 0.05), ("v2", 0.05)):
        out[f"{budget}|{cap}"] = main(budget, cap)
    with open(__import__("sim").ROOT / "search_results.json", "w") as f:
        json.dump(out, f, default=float, indent=1)
    sys.stdout.flush()
