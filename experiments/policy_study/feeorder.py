import numpy as np
from search import d, I, rows, n
Z = np.load(__import__("sim").ROOT / "P_retfeat.npz")
FEE = 0.008
ORDERS = {"yaml order": [0, 1, 2, 3, 4, 5], "web last": [0, 1, 2, 4, 5, 3]}
def choose(P, tau, order):
    Po = P[:, order]
    ok = Po >= tau
    # argmax fallback: ties go to the earlier route in the order
    first = np.where(ok.any(1), ok.argmax(1), Po.argmax(1))
    return np.array(order)[first]
def report(name, Ps, tau, order):
    acc, cost, web, large = [], [], [], []
    for P in Ps:
        k = choose(P, tau, ORDERS[order])
        acc.append(d.corr1[rows, k].mean()); cost.append(d.C1[rows, k].mean())
        web.append((k == I["small_web"]).mean()); large.append(np.isin(k, [4, 5]).mean())
    a, c, w, l = map(np.mean, (acc, cost, web, large))
    print(f"{name:22s} {order:10s} tau {tau:.2f}: acc {a:.4f} model {c*1e6:6.1f} web {w:.3f} large {l:.2f}  with fees {(c + w*FEE)*1e6:7.1f}")
sets = {
    "current features": [d.extra[f"P_oof_{s}"] for s in (7, 11, 23)],
    "+ dense match": [Z[f"+ dense match|{s}"] for s in (7, 11, 23)],
    "+ dense + bm25": [Z[f"+ dense + bm25 match|{s}"] for s in (7, 11, 23)],
}
for name, Ps in sets.items():
    for order in ORDERS:
        for tau in (0.75, 0.8, 0.85, 0.9):
            report(name, Ps, tau, order)
cats = np.array(d.cats)
print("fixed large_rag", d.corr1[:, 5].mean(), d.C1[:, 5].mean()*1e6)
print("excluding current events (n=970):")
m = cats != "current"
for name, Ps in sets.items():
    for order in ORDERS:
        k = choose(Ps[0], 0.8, ORDERS[order])
        print(f"  {name:22s} {order:10s}: acc {d.corr1[rows, k][m].mean():.4f} model {d.C1[rows, k][m].mean()*1e6:6.1f} web {(k == 3)[m].mean():.3f}")
print("  fixed", d.corr1[m, 5].mean(), d.C1[m, 5].mean()*1e6)
