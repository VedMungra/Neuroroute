"""Best free combination, nested CV: router features x route order x learned deferral."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from search import d, I, R, rows, n, SMALL_TIER
from learned import AF
Z = np.load(__import__("sim").ROOT / "P_retfeat.npz")
FEE = 0.008
ORDERS = {"yaml": [0, 1, 2, 3, 4, 5], "web last": [0, 1, 2, 4, 5, 3]}
def choose(P, tau, order):
    Po = P[:, order]; ok = Po >= tau
    return np.array(order)[np.where(ok.any(1), ok.argmax(1), Po.argmax(1))]
def feats(P, pick, tgt):
    ent = -(np.clip(P, 1e-6, 1) * np.log(np.clip(P, 1e-6, 1))).sum(1)
    return np.column_stack([P, P[rows, pick], P[rows, tgt], P.max(1), ent, np.eye(len(R))[pick], AF[rows, pick]])
def outcome(pick, tgt, go, elig):
    corr = np.where(elig, d.corr3[rows, pick], d.corr1[rows, pick])
    corr = np.where(go, d.corr1[rows, tgt], corr)
    cost = np.where(elig, d.C3[rows, pick], d.C1[rows, pick])
    cost = np.where(go, cost + d.C1[rows, tgt], cost)
    web = (pick == I["small_web"]) | (go & (tgt == I["small_web"]))
    return corr, cost, web
def nested(Pkey, order, defer, budget, tau_grid=(0.75, 0.8, 0.85, 0.9)):
    res = []
    for seed in (7, 11, 23):
        P = d.extra[f"P_oof_{seed}"] if Pkey == "current" else Z[f"{Pkey}|{seed}"]
        P0 = d.extra[f"P_oof_{seed}"]
        folds = d.extra[f"folds_{seed}"]
        base = choose(P0, 0.8, ORDERS["yaml"])
        bc, bk = d.corr1[rows, base], d.C1[rows, base]
        oc, ok_, ow = np.zeros(n), np.zeros(n), np.zeros(n)
        for f in np.unique(folds):
            tr, te = folds != f, folds == f
            B = {"v2": bk[tr].mean(), "fixed": d.C1[tr, 5].mean(), "none": np.inf}[budget]
            best = None
            for tau in tau_grid:
                pick = choose(P, tau, ORDERS[order])
                tgt = np.where(P[:, 4] > P[:, 5], 4, 5)
                elig = SMALL_TIER[pick] & defer
                if defer:
                    X = feats(P, pick, tgt); y = d.corr3[rows, pick]
                    q = np.zeros(n)
                    inner = np.where(tr & elig)[0]
                    g = np.random.default_rng(seed * 10 + int(f)).integers(0, 4, len(inner))
                    for h in range(4):
                        a, b = inner[g != h], inner[g == h]
                        q[b] = LogisticRegression(max_iter=2000).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
                    m = tr & elig
                    clf = LogisticRegression(max_iter=2000).fit(X[m], y[m])
                    q[~tr] = clf.predict_proba(X[~tr])[:, 1]
                    gain = P[rows, tgt] - q
                    margins = np.linspace(-0.5, 0.8, 27)
                else:
                    gain = np.zeros(n); margins = [np.inf]
                for mg in margins:
                    go = elig & (gain > mg)
                    c, k, w = outcome(pick, tgt, go, elig)
                    if k[tr].mean() <= B:
                        s = c[tr].mean() - 1e-3 * k[tr].mean() / 1e-4
                        if best is None or s > best[0]:
                            best = (s, tau, mg, c, k, w)
            _, tau, mg, c, k, w = best
            oc[te], ok_[te], ow[te] = c[te], k[te], w[te]
        res.append((oc, ok_, ow, oc - bc))
    acc = np.mean([r[0].mean() for r in res]); cost = np.mean([r[1].mean() for r in res]); web = np.mean([r[2].mean() for r in res])
    g = np.mean([r[3] for r in res], axis=0)
    print(f"{Pkey:22s} {order:8s} defer={defer!s:5s} budget {budget:5s}: acc {acc:.4f} model {cost*1e6:6.1f} web {web:.3f} with fees {(cost+web*FEE)*1e6:7.1f}  vs v2 {g.mean()*100:+.2f} (se {g.std(ddof=1)/np.sqrt(n)*100:.2f})", flush=True)
for Pkey in ("current", "+ dense + bm25 match", "+ dense match"):
    for order in ("yaml", "web last"):
        for defer in (False, True):
            for budget in (("v2", "fixed") if not defer else ("fixed", "none")):
                nested(Pkey, order, defer, budget)
