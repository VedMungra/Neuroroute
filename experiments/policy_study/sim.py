"""Simulate routing and escalation policies from stored answers.

A policy decides, per question, which routes to call, how many samples to take, and which
answer to return. Accuracy and cost come from the stored answers of every route, so nothing
here calls a model. Costs are model tokens, as in the benchmark.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
SMALL = ("small", "small_math", "small_rag", "small_web")


@dataclass
class Data:
    routes: list[str]
    cats: list[str]
    queries: list[str]
    X: np.ndarray
    S: np.ndarray  # (n, R, 3) per-sample correctness, -1 = absent
    C1: np.ndarray  # cost of one sample
    C3: np.ndarray  # cost of three samples
    canon: list  # canonical answers per question, route, sample
    extra: dict

    @property
    def n(self) -> int:
        return len(self.cats)

    def __post_init__(self):
        n, R = self.S.shape[:2]
        self.corr1 = (self.S[:, :, 0] == 1).astype(float)
        self.agree2 = np.full((n, R), np.nan)
        self.agree3 = np.full((n, R), np.nan)
        self.corr3 = self.corr1.copy()
        for i in range(n):
            for j in range(R):
                c = self.canon[i][j]
                if len(c) >= 3:
                    self.agree2[i, j] = float(c[0] == c[1])
                    counts = {a: c.count(a) for a in c}
                    top = max(counts.values())
                    maj = next(a for a in c if counts[a] == top)  # ties: earliest
                    self.agree3[i, j] = top / len(c)
                    self.corr3[i, j] = float(self.S[i, j, c.index(maj)] == 1)
        self.C2 = self.C1 + (self.C3 - self.C1) / 2
        self.idx = {r: k for k, r in enumerate(self.routes)}
        self.small = np.array([r in SMALL for r in self.routes])


def load(name: str) -> Data:
    z = np.load(ROOT / f"{name}.npz")
    meta = json.loads((ROOT / f"{name}_meta.json").read_text(encoding="utf-8"))
    extra = {k: z[k] for k in z.files if k not in ("X", "S", "C1", "C3", "LAT", "ERR")}
    return Data(
        meta["routes"], meta["categories"], meta["queries"], z["X"], z["S"], z["C1"], z["C3"],
        meta["canon"], extra,
    )


def choose(P: np.ndarray, tau: float) -> np.ndarray:
    """The production rule: cheapest route (routes are in cost order) with p >= tau, else
    the route with the highest p."""
    ok = P >= tau
    first = np.where(ok.any(1), ok.argmax(1), P.argmax(1))
    return first


def evaluate(d: Data, picks, correct, cost, escalated=None) -> dict:
    out = {
        "accuracy": float(np.mean(correct)),
        "cost": float(np.mean(cost)),
        "large": float(np.mean([d.routes[k].startswith("large") for k in picks])),
    }
    if escalated is not None:
        out["escalated"] = float(np.mean(escalated))
    return out


# --- policies -----------------------------------------------------------------------------


def router_only(d: Data, P, tau=0.8):
    picks = choose(P, tau)
    rows = np.arange(d.n)
    return picks, d.corr1[rows, picks], d.C1[rows, picks], np.zeros(d.n)


def utility(d: Data, P, lam: float, mean_cost: np.ndarray):
    """argmax_r p_r - lam * cost_r (cost in units of $0.0001)."""
    picks = (P - lam * mean_cost[None, :] / 1e-4).argmax(1)
    rows = np.arange(d.n)
    return picks, d.corr1[rows, picks], d.C1[rows, picks], np.zeros(d.n)


def target_for(d: Data, P, pick: int, i: int, mode: str) -> int | None:
    r = d.routes[pick]
    if mode == "ladder":
        t = {"small": "large", "small_rag": "large_rag", "small_math": "large"}.get(r)
        return None if t is None else d.idx[t]
    if mode == "best_large":
        cands = [d.idx["large"], d.idx["large_rag"]]
    elif mode == "best_costlier":
        cands = list(range(pick + 1, len(d.routes)))
    else:
        raise ValueError(mode)
    return max(cands, key=lambda j: P[i, j]) if cands else None


def agree_cascade(d: Data, P, tau=0.8, k=3, mode="ladder", band=1.01, min_gain=-1.0):
    """Small-model picks with router p below `band` take k samples; if they disagree, escalate
    to the target route (if its router p beats the pick's by at least min_gain)."""
    picks = choose(P, tau)
    corr, cost, esc, final = [], [], [], []
    for i, j in enumerate(picks):
        if not d.small[j] or np.isnan(d.agree3[i, j]) or P[i, j] >= band:
            corr.append(d.corr1[i, j]), cost.append(d.C1[i, j]), esc.append(0), final.append(j)
            continue
        agree = d.agree2[i, j] == 1.0 if k == 2 else d.agree3[i, j] == 1.0
        c_samples = d.C2[i, j] if k == 2 else d.C3[i, j]
        t = target_for(d, P, j, i, mode)
        if not agree and t is not None and P[i, t] - P[i, j] >= min_gain:
            corr.append(d.corr1[i, t]), cost.append(c_samples + d.C1[i, t]), esc.append(1)
            final.append(t)
        else:
            a = d.corr1[i, j] if k == 2 else d.corr3[i, j]
            corr.append(a), cost.append(c_samples), esc.append(0), final.append(j)
    return np.array(final), np.array(corr), np.array(cost), np.array(esc)


def cross_check(d: Data, P, tau=0.8, partner="auto", mode="ladder", band=1.01):
    """Small-model picks also ask a second cheap route; if the two answers differ, escalate."""
    picks = choose(P, tau)
    corr, cost, esc, final = [], [], [], []
    pairs = {"small": "small_rag", "small_rag": "small", "small_math": "small", "small_web": "small_rag"}
    for i, j in enumerate(picks):
        if not d.small[j] or P[i, j] >= band:
            corr.append(d.corr1[i, j]), cost.append(d.C1[i, j]), esc.append(0), final.append(j)
            continue
        q = d.idx[pairs[d.routes[j]]] if partner == "auto" else d.idx[partner]
        same = d.canon[i][j][0] == d.canon[i][q][0]
        t = target_for(d, P, j, i, mode)
        if not same and t is not None:
            corr.append(d.corr1[i, t]), cost.append(d.C1[i, j] + d.C1[i, q] + d.C1[i, t])
            esc.append(1), final.append(t)
        else:
            corr.append(d.corr1[i, j]), cost.append(d.C1[i, j] + d.C1[i, q]), esc.append(0)
            final.append(j)
    return np.array(final), np.array(corr), np.array(cost), np.array(esc)
