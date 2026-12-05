"""Retrieval recall for document questions: does the top-k contain the question's own passage?"""
import json, math, re, collections
import numpy as np
from neuroroute.eval import data as dataset
from neuroroute.tools.retrieval import Embedder
from neuroroute.eval.harness import ORACLE, oracle_table

root = "data/"
passages = [json.loads(l) for l in open(root + "passages.jsonl", encoding="utf-8")]
pid = np.array([p["id"] for p in passages])
qs = {s: [q for q in dataset.load_queries(s) if q["category"] == "doc"] for s in ("dev+", "test2")}
emb = Embedder()
m = emb._model
P_text = np.asarray(list(m.passage_embed([p["text"] for p in passages])), np.float32)
P_title = np.asarray(list(m.passage_embed([f'{p.get("title","")}\n{p["text"]}' for p in passages])), np.float32)
P_plain = emb.embed([p["text"] for p in passages])  # what the index holds now
print("passage_embed == embed for text?", np.allclose(P_text, P_plain, atol=1e-4))

tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
STOP = set("the a an of in on at to for and or is was were are be by with as from that this which what who whom whose when where why how did does do it its his her their they he she".split())
docs = [[t for t in tok(p.get("title", "") + " " + p["text"]) if t not in STOP] for p in passages]
N = len(docs); avgdl = sum(map(len, docs)) / N
df = collections.Counter(t for d in docs for t in set(d))
tfs = [collections.Counter(d) for d in docs]
def bm25(q, k1=1.2, b=0.75):
    s = np.zeros(N)
    for t in set(x for x in tok(q) if x not in STOP):
        if t not in df: continue
        idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
        for i, tf in enumerate(tfs):
            f = tf.get(t)
            if f: s[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(docs[i]) / avgdl))
    return s
def rank_of(scores, gold):
    order = np.argsort(-scores)
    return int(np.where(pid[order] == gold)[0][0])
def rrf(*score_lists, k=60):
    tot = np.zeros(N)
    for s in score_lists:
        r = np.empty(N); r[np.argsort(-s)] = np.arange(N)
        tot += 1 / (k + r)
    return tot
table = oracle_table(dataset.read_jsonl(ORACLE))
for split, items in qs.items():
    texts = [q["query"] for q in items]
    Q_plain = emb.embed(texts)
    Q_query = np.asarray(list(m.query_embed(texts)), np.float32)
    ranks = collections.defaultdict(list)
    for i, q in enumerate(items):
        g = q["doc_id"]
        b = bm25(q["query"])
        variants = {
            "now: embed/embed": Q_plain[i] @ P_plain.T,
            "query_embed/text": Q_query[i] @ P_text.T,
            "query_embed/title+text": Q_query[i] @ P_title.T,
            "bm25": b,
            "rrf(now,bm25)": rrf(Q_plain[i] @ P_plain.T, b),
            "rrf(qe/title,bm25)": rrf(Q_query[i] @ P_title.T, b),
        }
        for k, s in variants.items():
            ranks[k].append(rank_of(s, g))
    print(split, len(items))
    for k, r in ranks.items():
        r = np.array(r)
        print(f"  {k:24s} R@1 {np.mean(r<1):.3f} R@4 {np.mean(r<4):.3f} R@6 {np.mean(r<6):.3f} R@8 {np.mean(r<8):.3f}")
    r = np.array(ranks["now: embed/embed"]) < 4
    for route in ("small_rag", "large_rag"):
        c = np.array([bool(table[q["id"]][route].get("correct")) for q in items])
        print(f"  {route}: acc when gold in top4 {c[r].mean():.3f} (n={r.sum()}), when missed {c[~r].mean():.3f} (n={(~r).sum()})")
