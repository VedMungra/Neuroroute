"""labels.json: my reading of (a) every answer the fair scorer flips to right and (b) every answer
it still marks wrong for v2 and the fixed pipeline. yes = right in meaning, part = arguable, no = wrong."""
import json, sys
here = sys.argv[1]
flipped = json.load(open(f"{here}/flipped.json", encoding="utf-8"))
resid = json.load(open(f"{here}/residual.json", encoding="utf-8"))
FLIP_NO = ["A stylized fish, often a mullet"]
FLIP_PART = ["From the eastern U.S. to the western frontier", "Apricot kernels (often with almonds)",
             "1806\u20111814", "Cooper's Hill Cheese\u2011Rolling", "a fraction of a second"]
out = []
for x in flipped:
    lab = "no" if any(s in x["a"] for s in FLIP_NO) else "part" if any(s in x["a"] for s in FLIP_PART) else "yes"
    out.append({"kind": "flipped by fair scorer", "id": x["id"], "category": x["cat"], "routes": x["routes"],
                "answer": x["a"], "gold": x["gold"][:5], "label": lab})
# residuals: test in file order; dev deduplicated by (id, answer) in file order (as read)
TEST_YES, TEST_PART = {14, 15, 26, 27, 28, 29, 30}, {22, 23}
DEV_YES = {0, 2, 25, 26, 27, 28, 32, 33, 66, 70, 73, 76, 77, 84, 85, 93, 97, 101, 103, 110, 116, 117, 134,
           138, 142, 144, 148, 149, 150, 152, 154, 157, 159, 161, 162, 163, 168, 169, 174, 175, 176, 177}
DEV_PART = {1, 7, 20, 79, 114, 122, 136, 137, 145, 158, 166}
test = [x for x in resid if x["set"] == "test"]
for n, x in enumerate(test):
    lab = "yes" if n in TEST_YES else "part" if n in TEST_PART else "no"
    out.append({"kind": "still wrong", "set": "test2", "who": [x["who"]], "id": x["id"], "category": x["cat"],
                "route": x["route"], "answer": x["a"], "gold": x["gold"], "label": lab})
seen = {}
for x in resid:
    if x["set"] == "dev":
        seen.setdefault((x["id"], x["a"]), {**x, "who": []})["who"].append(x["who"])
for n, x in enumerate(seen.values()):
    lab = "yes" if n in DEV_YES else "part" if n in DEV_PART else "no"
    out.append({"kind": "still wrong", "set": "dev+", "who": x["who"], "id": x["id"], "category": x["cat"],
                "route": x["route"], "answer": x["a"], "gold": x["gold"], "label": lab})
json.dump(out, open(f"{here}/labels.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
import collections
c = collections.Counter((o["kind"], o.get("set", ""), o["label"]) for o in out)
for k in sorted(c): print(k, c[k])
for s in ("test2", "dev+"):
    for who in ("v2", "fixed"):
        lab = collections.Counter(o["label"] for o in out if o.get("set") == s and who in o.get("who", []))
        print(s, who, dict(lab))
