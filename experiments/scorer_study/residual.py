"""Answers the fair scorer still marks wrong: v2's pick and the fixed pipeline, test2 and dev."""
import json, sys
import numpy as np
import sim
from neuroroute.eval import data as dataset
from neuroroute.eval.harness import ORACLE, oracle_table

table = oracle_table(dataset.read_jsonl(ORACLE))
gold = {q["id"]: q for s in ("dev+", "test2") for q in dataset.load_queries(s)}
out = []
for name, P in (("test_fair", None), ("dev_fair", "P_oof_7")):
    d = sim.load(name)
    meta = json.loads((sim.ROOT / f"{name}_meta.json").read_text(encoding="utf-8"))
    picks = sim.choose(d.extra["P_v2"] if P is None else d.extra[P], 0.8)
    lr = d.idx["large_rag"]
    for i, qid in enumerate(meta["ids"]):
        for who, j in (("v2", picks[i]), ("fixed", lr)):
            if d.corr1[i, j] == 1:
                continue
            r = d.routes[j]
            row = table[qid][r]
            a = (row.get("samples") or [row.get("answer") or ""])[0]
            q = gold[qid]
            g = q["gold"] if isinstance(q["gold"], list) else [q["gold"]]
            out.append({"set": name.split("_")[0], "who": who, "route": r, "id": qid, "cat": q["category"], "q": q["query"], "a": a, "gold": g[:5]})
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
import collections
print(collections.Counter((x["set"], x["who"]) for x in out))
