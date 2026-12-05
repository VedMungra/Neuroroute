"""Router retrained on fair labels: out of fold on dev (3 shuffles), and fit on all dev for test.
Scored with the fair scorer, next to router v2 (trained on strict labels)."""
import numpy as np
import sim
from neuroroute.eval.train import fit_router, oof_predictions

dev, test = sim.load("dev_fair"), sim.load("test_fair")
dev_s = sim.load("dev")
routes = dev.routes
Yf = dev.corr3  # fair label: the route's majority answer is right
Ys = dev_s.corr3
print("label changes:", int((Yf != Ys).sum()), "of", Yf.size, "cells")
rows = np.arange(dev.n)
res = {"v2 (strict labels)": [], "v3 (fair labels)": []}
cost = {"v2 (strict labels)": [], "v3 (fair labels)": []}
saved = {}
for seed in (7, 11, 23):
    folds = dev.extra[f"folds_{seed}"]
    Pf = oof_predictions("extratrees", dev.X, Yf, folds, routes)
    saved[f"P_oof_fair_{seed}"] = Pf
    for name, P in (("v2 (strict labels)", dev.extra[f"P_oof_{seed}"]), ("v3 (fair labels)", Pf)):
        pk = sim.choose(P, 0.8)
        res[name].append(dev.corr1[rows, pk].mean())
        cost[name].append(dev.C1[rows, pk].mean())
    print("seed", seed, {k: round(v[-1], 4) for k, v in res.items()}, flush=True)
for k in res:
    print(f"dev  {k:20} accuracy {np.mean(res[k]):.4f} cost ${np.mean(cost[k]):.6f}")
np.savez(sim.ROOT / "P_oof_fair.npz", **saved)
bundle = fit_router("extratrees", dev.X, Yf, routes, True)
Pt = bundle.predict_matrix(test.X)
np.savez(sim.ROOT / "P_test_fair.npz", P_v3=Pt)
tr = np.arange(test.n)
for name, P in (("v2 (strict labels)", test.extra["P_v2"]), ("v3 (fair labels)", Pt)):
    pk = sim.choose(P, 0.8)
    web = (pk == test.idx["small_web"]).mean()
    print(f"test {name:20} accuracy {test.corr1[tr, pk].mean():.4f} cost ${test.C1[tr, pk].mean():.6f} web {web:.3f}")
print(f"test fixed                accuracy {test.corr1[:, test.idx['large_rag']].mean():.4f}")
