"""Same router, same answers, DeepInfra token prices: what accuracy does the old budget buy?
tau chosen on four folds (highest accuracy within budget), scored on the fifth; 3 shuffles."""
import numpy as np, sim
RATIO = {"small": 0.232, "large": 0.169}
TAUS = [0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.99, 1.01]
for name, Pk in (("dev_fair", None), ("dev", None)):
    d = sim.load(name)
    s = np.array([RATIO["small" if r.startswith("small") else "large"] for r in d.routes])
    rows = np.arange(d.n)
    for label, C in (("Groq", d.C1), ("DeepInfra", d.C1 * s[None, :])):
        for budget_name, B in (("v2 today ($0.000254)", 0.000254), ("v2 at new prices", None)):
            acc, cost, large, web = [], [], [], []
            for seed in (7, 11, 23):
                P = d.extra[f"P_oof_{seed}"]; folds = d.extra[f"folds_{seed}"]
                pick = np.zeros(d.n, int)
                for f in np.unique(folds):
                    tr, te = folds != f, folds == f
                    Bf = B if B is not None else C[tr][np.arange(tr.sum()), sim.choose(P[tr], 0.8)].mean()
                    best = None
                    for t in TAUS:
                        pk = sim.choose(P[tr], t); r = np.arange(tr.sum())
                        a, c = d.corr1[tr][r, pk].mean(), C[tr][r, pk].mean()
                        if c <= Bf * 1.0001 and (best is None or a > best[0]):
                            best = (a, t)
                    t = best[1] if best else 0.8
                    pick[te] = sim.choose(P[te], t)
                acc.append(d.corr1[rows, pick].mean()); cost.append(C[rows, pick].mean())
                large.append(np.mean([d.routes[k].startswith("large") for k in pick])); web.append((pick == d.idx["small_web"]).mean())
            print(f"{name:8} {label:9} budget {budget_name:22} acc {np.mean(acc):.4f} cost ${np.mean(cost):.6f} large {np.mean(large):.2f} web {np.mean(web):.3f}")
    print(f"{name:8} always large_rag acc {d.corr1[:, d.idx['large_rag']].mean():.4f}; always large acc {d.corr1[:, d.idx['large']].mean():.4f}")
