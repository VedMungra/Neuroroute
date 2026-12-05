"""When v2 sends a math question to plain 'small', how would small_math (calculator) have done?"""
import numpy as np, sim
for name in ("dev_fair", "test_fair"):
    d = sim.load(name)
    cats = np.array(d.cats); rows = np.arange(d.n)
    keys = ["P_v2"] if "P_v2" in d.extra else [f"P_oof_{s}" for s in (7, 11, 23)]
    for key in keys:
        P = d.extra[key]
        pk = sim.choose(P, 0.8)
        m = (cats == "math")
        on_small = m & (pk == d.idx["small"])
        print(f"{name} {key}: math n={m.sum()}, v2 picks small for {on_small.sum()}, picks {dict(zip(*np.unique([d.routes[k] for k in pk[m]], return_counts=True)))}")
        for r in ("small", "small_math", "large", "large_rag"):
            j = d.idx[r]
            print(f"     on those: {r:10} first-answer acc {d.corr1[on_small, j].mean():.3f}  majority-of-3 {d.corr3[on_small, j].mean():.3f}  cost ${d.C1[on_small, j].mean():.6f}")
        # rule: math picked as small -> small_math instead
        pk2 = pk.copy(); pk2[on_small] = d.idx["small_math"]
        print(f"     overall acc v2 {d.corr1[rows, pk].mean():.4f} -> rule {d.corr1[rows, pk2].mean():.4f}; cost ${d.C1[rows, pk].mean():.6f} -> ${d.C1[rows, pk2].mean():.6f}")
        # which signal could detect math at run time? the router's own small_math probability
        print(f"     all math: small {d.corr1[m, d.idx['small']].mean():.3f} small_math {d.corr1[m, d.idx['small_math']].mean():.3f} large {d.corr1[m, d.idx['large']].mean():.3f}")
