"""Cost per question if small/large ran on another provider: stored token counts x new prices."""
import json, collections
import numpy as np
import sim
rows = [json.loads(l) for l in open("data/oracle.jsonl", encoding="utf-8")]
GROQ = {"small": (0.17, 0.36), "large": (0.33, 0.71)}
DEEPINFRA = {"small": (0.03, 0.14), "large": (0.037, 0.17)}
tier = lambda r: "small" if r.startswith("small") else "large"
# sanity: tokens x Groq price reproduces the stored cost?
err = []
for x in rows:
    if x.get("tokens_in") is None or not x.get("cost_usd"):
        continue
    pi, po = GROQ[tier(x["route"])]
    est = (x["tokens_in"] * pi + x["tokens_out"] * po) / 1e6
    err.append(est / x["cost_usd"])
print("Groq price x tokens / stored cost: median", round(float(np.median(err)), 3), "p10/p90", np.round(np.percentile(err, [10, 90]), 3))
ratio = {}
for t in ("small", "large"):
    tin = sum(x["tokens_in"] for x in rows if tier(x["route"]) == t and x.get("tokens_in"))
    tout = sum(x["tokens_out"] for x in rows if tier(x["route"]) == t and x.get("tokens_out"))
    g = tin * GROQ[t][0] + tout * GROQ[t][1]
    di = tin * DEEPINFRA[t][0] + tout * DEEPINFRA[t][1]
    ratio[t] = di / g
    print(t, "tokens in/out", tin, tout, "DeepInfra / Groq cost", round(di / g, 3))
d = sim.load("dev")
scale = np.array([ratio[tier(r)] for r in d.routes])
rows_ = np.arange(d.n)
for label, s in (("Groq (now)", np.ones_like(scale)), ("DeepInfra bf16", scale)):
    C1 = d.C1 * s[None, :]
    v2 = np.mean([C1[rows_, sim.choose(d.extra[f"P_oof_{k}"], 0.8)].mean() for k in (7, 11, 23)])
    print(f"{label:15} v2 router ${v2:.6f}/q   fixed (large_rag) ${C1[:, d.idx['large_rag']].mean():.6f}/q   per 1,000 questions: v2 ${v2*1000:.3f}, fixed ${C1[:, d.idx['large_rag']].mean()*1000:.3f}")
