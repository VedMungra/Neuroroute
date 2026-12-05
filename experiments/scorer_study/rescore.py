"""dev_fair / test_fair arrays: the study arrays with every sample re-scored by the fair scorer,
then the headline numbers under both scorers."""
import json
import numpy as np
import fair, sim
from neuroroute.eval import data as dataset
from neuroroute.eval.harness import ORACLE, oracle_table

table = oracle_table(dataset.read_jsonl(ORACLE))
gold = {q["id"]: q for s in ("dev+", "test2") for q in dataset.load_queries(s)}
fair.RULES = set(fair.DEFAULT_RULES)
for name in ("dev", "test"):
    z = dict(np.load(sim.ROOT / f"{name}.npz"))
    meta = json.loads((sim.ROOT / f"{name}_meta.json").read_text(encoding="utf-8"))
    S = z["S"].copy()
    for i, qid in enumerate(meta["ids"]):
        q = gold[qid]
        for j, r in enumerate(meta["routes"]):
            row = table[qid][r]
            samples = row.get("samples") or [row.get("answer") or ""]
            for k, a in enumerate(samples[:3]):
                S[i, j, k] = int(fair.score(q["category"], a or "", q["gold"]))
    z["S"] = S
    np.savez(sim.ROOT / f"{name}_fair.npz", **z)
    (sim.ROOT / f"{name}_fair_meta.json").write_text(json.dumps(meta), encoding="utf-8")

def summary(name):
    d = sim.load(name)
    rows = np.arange(d.n)
    lr = d.idx["large_rag"]
    cats = np.array(d.cats)
    out = {"fixed": d.corr1[:, lr].mean(), "oracle": d.corr1.max(1).mean()}
    if "P_v2" in d.extra:
        picks = sim.choose(d.extra["P_v2"], 0.8)
        out["v2"] = d.corr1[rows, picks].mean()
    else:
        out["v2"] = np.mean([d.corr1[rows, sim.choose(d.extra[f"P_oof_{s}"], 0.8)].mean() for s in (7, 11, 23)])
        picks = sim.choose(d.extra["P_oof_7"], 0.8)
    per = {c: (round(d.corr1[cats == c, lr].mean(), 3), round(d.corr1[rows, picks][cats == c].mean(), 3), int((cats == c).sum())) for c in sorted(set(cats))}
    nonnews = cats != "current"
    out["fixed_nonnews"] = d.corr1[nonnews, lr].mean()
    return {k: round(float(v), 4) for k, v in out.items()}, per

for name in ("dev", "test"):
    for suffix in ("", "_fair"):
        s, per = summary(name + suffix)
        print(f"{name+suffix:9}", s)
        print("          per category (fixed, v2/oof7, n):", per)
