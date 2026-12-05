import itertools
import numpy as np
from sim import load
def vote(d, members, i):
    """majority of first-sample canonical answers; ties -> earliest member in the list."""
    keys = [d.canon[i][d.idx[r]][0] for r in members]
    counts = {k: keys.count(k) for k in keys}
    top = max(counts.values())
    win = next(k for k in keys if counts[k] == top)
    j = d.idx[members[keys.index(win)]]
    return d.corr1[i, j]
for name in ("dev", "test"):
    d = load(name)
    cats = np.array(d.cats)
    res = []
    for size in (2, 3, 4, 5):
        for members in itertools.permutations(d.routes, size):
            if "small_math" in members: continue
            if size >= 3 and list(members[1:]) != sorted(members[1:], key=d.routes.index):  # first = tie-break, rest in order
                continue
            acc = np.mean([vote(d, members, i) for i in range(d.n)])
            cost = sum(d.C1[:, d.idx[r]].mean() for r in members)
            res.append((acc, cost, members))
    res.sort(key=lambda t: -t[0])
    print(name, "top committees (acc, cost $/q x1e6)")
    for acc, cost, m in res[:12]:
        print(f"  {acc:.3f} {cost*1e6:6.0f} {m}")
