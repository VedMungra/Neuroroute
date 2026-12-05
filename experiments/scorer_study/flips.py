"""Strict vs fair on every stored first answer (dev+ and test2); per-rule contribution."""
import collections, json, sys
import fair
from neuroroute.answers import normalize
from neuroroute.eval import data as dataset
from neuroroute.eval.harness import ORACLE, oracle_table
from neuroroute.eval.scorers import score as strict

table = oracle_table(dataset.read_jsonl(ORACLE))
qs = {s: [q for q in dataset.load_queries(s) if q.get("input") != "audio"] for s in ("dev+", "test2")}
rows = [(s, q, r, row.get("answer") or "") for s in qs for q in qs[s] for r, row in table[q["id"]].items()]
base = [bool(strict(q["category"], a, q["gold"])["correct"]) for _, q, _, a in rows]
fair.RULES = set(fair.DEFAULT_RULES)
full = [fair.score(q["category"], a, q["gold"]) for _, q, _, a in rows]
print("rows", len(rows))
for s in qs:
    for cat in ("fact", "doc", "math", "current", "all"):
        idx = [i for i, (ss, q, _, _) in enumerate(rows) if ss == s and (cat == "all" or q["category"] == cat)]
        if idx:
            print(f"{s:6} {cat:8} strict {sum(base[i] for i in idx)/len(idx):.3f} fair {sum(full[i] for i in idx)/len(idx):.3f}  n={len(idx)}")
up = [i for i in range(len(rows)) if full[i] and not base[i]]
down = [i for i in range(len(rows)) if base[i] and not full[i]]
print("wrong->right", len(up), "right->wrong", len(down))
for i in down[:20]:
    s, q, r, a = rows[i]; print("  DOWN", q["id"], r, repr(a[:80]), q["gold"][:3] if isinstance(q["gold"], list) else q["gold"])
# per-rule: flips lost when one rule is switched off
for rule in sorted(fair.DEFAULT_RULES):
    fair.RULES = set(fair.DEFAULT_RULES) - {rule}
    lost = sum(1 for i in up if not fair.score(rows[i][1]["category"], rows[i][3], rows[i][1]["gold"]))
    print(f"  without {rule:14} loses {lost}")
fair.RULES = set(fair.DEFAULT_RULES)
pairs = {}
for i in up:
    s, q, r, a = rows[i]
    k = (q["id"], normalize(a))
    if k not in pairs:
        pairs[k] = {"id": q["id"], "cat": q["category"], "q": q["query"], "gold": q["gold"] if isinstance(q["gold"], list) else [q["gold"]], "a": a, "routes": []}
    pairs[k]["routes"].append(r)
json.dump(list(pairs.values()), open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("unique flipped pairs", len(pairs), collections.Counter(p["cat"] for p in pairs.values()))
