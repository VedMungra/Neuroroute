import json, re, collections
import neuroroute.answers as A
import neuroroute.eval.scorers as S
from neuroroute.eval import data as dataset

rows = [json.loads(l) for l in open("data/oracle.jsonl", encoding="utf-8")]
gold = {}
for s in ("dev", "dev2", "fresh", "test2"):
    for q in dataset.load_queries(s):
        gold[q["id"]] = q
MID = re.compile(r"\banswer\s*[*_]*\s*[:：]\s*(.+?)\s*$", re.I | re.S)
def reparse(a):
    a = a or ""
    m = MID.findall(a.splitlines()[-1] if a.strip() else "")
    return m[-1].strip().strip("*_`").strip() if m else a

orig_norm = A.normalize
def norm_split(s):
    s = A.plain(s).lower()
    s = re.sub(r"(?<=[a-z0-9])[-/](?=[a-z0-9])", " ", s)
    return orig_norm(s)
def run(name, parse=False, split=False):
    S.normalize = norm_split if split else orig_norm
    A.normalize = norm_split if split else orig_norm
    out = {}
    for r in rows:
        q = gold.get(r["id"])
        if q is None: continue
        a = reparse(r["answer"]) if parse else r["answer"]
        out[(r["id"], r["route"])] = bool(S.score(q["category"], a or "", q["gold"])["correct"])
    S.normalize = A.normalize = orig_norm
    return out
base = run("base")
for label, kw in (("parse fix", dict(parse=True)), ("hyphen split", dict(split=True)), ("both", dict(parse=True, split=True))):
    new = run(label, **kw)
    up = collections.Counter(); down = collections.Counter()
    for k, v in new.items():
        if v and not base[k]: up[(gold[k[0]]["category"], k[1])] += 1
        if base[k] and not v: down[(gold[k[0]]["category"], k[1])] += 1
    print(label, "wrong->right", sum(up.values()), "right->wrong", sum(down.values()))
    print("   up by cat", dict(collections.Counter(c for (c, _), n in up.items() for _ in range(n))))
    print("   up large_rag", {c: n for (c, r), n in up.items() if r == "large_rag"}, "down", dict(down))
n_answer = sum(1 for r in rows if re.search(r"\banswer\s*[:：]", (r["answer"] or ""), re.I))
print("answers that still contain 'Answer:'", n_answer, "of", len(rows))
by_route = collections.Counter(r["route"] for r in rows if re.search(r"\banswer\s*[:：]", (r["answer"] or ""), re.I))
print(by_route)
ex = [r["answer"] for r in rows if re.search(r"\banswer\s*[:：]", (r["answer"] or ""), re.I)][:6]
for e in ex: print("  ", repr(e[:160]))
