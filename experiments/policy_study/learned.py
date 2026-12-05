"""Learned deferral: replace the hand-set confidence weights with a model fitted on data.

After the router's pick answers (three samples for small-tier picks), a logistic model
estimates P(the answer is right) from the router's probabilities, the samples' agreement and
answer features. Escalate when the target route's router p exceeds that estimate by more
than a margin. The margin is chosen on the training folds under a cost budget; scored on
the held-out fold (nested, three fold shuffles).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from search import CHEAP, SMALL_TIER, Cfg, I, R, d, n, rows, run, start_routes

SEEDS = (7, 11, 23)


def answer_feats():
    """Per question and route, from the stored samples: agreement, distinct answers, is the
    majority numeric, its length in words, empty."""
    F = np.zeros((n, len(R), 5))
    for i in range(n):
        for j in range(len(R)):
            c = d.canon[i][j]
            if not c:
                continue
            counts = {a: c.count(a) for a in c}
            top = max(counts.values())
            maj = next(a for a in c if counts[a] == top)
            F[i, j] = [
                top / len(c),
                len(counts),
                float(maj.startswith("#")),
                min(len(maj.split()), 30) / 30,
                float(maj == ""),
            ]
    return F


AF = answer_feats()


def features(P, pick, tgt):
    ent = -(np.clip(P, 1e-6, 1) * np.log(np.clip(P, 1e-6, 1))).sum(1)
    onehot = np.eye(len(R))[pick]
    return np.column_stack([P, P[rows, pick], P[rows, tgt], P.max(1), ent, onehot, AF[rows, pick]])


def evaluate(budget: str, model_kind: str, start_tau: float, routes: str):
    accs, costs, gains = [], [], []
    for seed in SEEDS:
        P = d.extra[f"P_oof_{seed}"]
        folds = d.extra[f"folds_{seed}"]
        cbar = d.C1.mean(0)
        base = run(P, Cfg(), cbar)
        pick = start_routes(P, Cfg(tau=start_tau), cbar)
        tgt = np.where(P[:, I["large"]] > P[:, I["large_rag"]], I["large"], I["large_rag"])
        X = features(P, pick, tgt)
        y = d.corr3[rows, pick]  # the majority answer of the pick's samples
        elig = SMALL_TIER[pick] if routes == "small" else CHEAP[pick]
        out_c, out_k = np.zeros(n), np.zeros(n)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            m = tr & elig
            if model_kind == "logistic":
                clf = LogisticRegression(C=1.0, max_iter=2000)
            else:
                clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05)
            clf.fit(X[m], y[m])
            q = clf.predict_proba(X)[:, 1]
            # in-sample q on the training folds would be optimistic: use inner 4-fold OOF
            q_tr = np.zeros(n)
            inner = np.where(m)[0]
            rng = np.random.default_rng(seed + int(f))
            ifold = rng.integers(0, 4, len(inner))
            for g in range(4):
                a, b = inner[ifold != g], inner[ifold == g]
                if len(np.unique(y[a])) < 2:
                    q_tr[b] = y[a].mean()
                    continue
                c2 = clf.__class__(**clf.get_params()).fit(X[a], y[a])
                q_tr[b] = c2.predict_proba(X[b])[:, 1]
            gain = P[rows, tgt] - np.where(tr, q_tr, q)
            if budget == "v2":
                B = base[1][tr].mean()
            elif budget == "fixed":
                B = d.C1[tr, I["large_rag"]].mean()
            else:
                B = np.inf
            best = None
            for margin in np.linspace(-0.5, 0.8, 53):
                go = elig & (gain > margin)
                corr = np.where(elig, d.corr3[rows, pick], d.corr1[rows, pick])
                corr = np.where(go, d.corr1[rows, tgt], corr)
                cost = np.where(elig, d.C3[rows, pick], d.C1[rows, pick])
                cost = np.where(go, cost + d.C1[rows, tgt], cost)
                a_, c_ = corr[tr].mean(), cost[tr].mean()
                if c_ <= B and (best is None or a_ - 1e-3 * c_ / 1e-4 > best[0]):
                    best = (a_ - 1e-3 * c_ / 1e-4, margin, corr, cost)
            if best is None:
                out_c[te], out_k[te] = base[0][te], base[1][te]
                continue
            out_c[te], out_k[te] = best[2][te], best[3][te]
        accs.append(out_c.mean())
        costs.append(out_k.mean())
        gains.append(out_c - base[0])
    g = np.mean(gains, axis=0)
    print(
        f"  {model_kind:9s} start tau {start_tau:.2f} routes {routes:5s} budget {budget:5s}:"
        f" acc {np.mean(accs):.4f} cost {np.mean(costs)*1e6:6.1f}"
        f"  vs v2 {g.mean()*100:+.2f} pts (se {g.std(ddof=1)/np.sqrt(n)*100:.2f})",
        flush=True,
    )


if __name__ == "__main__":
    for kind in ("logistic", "boosting"):
        for budget in ("fixed", "none"):
            for tau in (0.8, 0.9, 1.01):
                for routes in ("small", "cheap"):
                    evaluate(budget, kind, tau, routes)
