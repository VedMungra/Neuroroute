"""Cost estimates for the proposed pilots, from stored token counts."""
import json
import numpy as np
from neuroroute.eval import data as dataset
rows = [json.loads(l) for l in open("data/oracle.jsonl", encoding="utf-8")]
test2 = {q["id"] for q in dataset.load_queries("test2")}
by = {}
for x in rows:
    by.setdefault(x["route"], []).append(x)
def avg(route, f):
    v = [x[f] for x in by[route] if x.get(f) is not None]
    return float(np.mean(v))
for r in by:
    print(f"{r:10} avg tokens in {avg(r,'tokens_in'):6.0f} out {avg(r,'tokens_out'):6.0f}")
# Pilot 1: same models on DeepInfra, test2, routes without web, 3 samples on small tiers
DI = {"small": (0.03, 0.14), "large": (0.037, 0.17)}
cost1 = 0.0
for x in rows:
    if x["id"] not in test2 or x["route"] == "small_web" or x.get("tokens_in") is None:
        continue
    t = "small" if x["route"].startswith("small") else "large"
    k = 3 if t == "small" else 1
    cost1 += k * (x["tokens_in"] * DI[t][0] + x["tokens_out"] * DI[t][1]) / 1e6
print(f"pilot 1 (DeepInfra, test2, 5 routes): ${cost1:.3f}")
# Pilot 2: candidate models x 2 routes (no tools, documents) x N questions; output tokens 1x and 3x of gpt-oss-120b
tin_plain, tin_rag = avg("large", "tokens_in"), avg("large_rag", "tokens_in")
tout = (avg("large", "tokens_out") + avg("large_rag", "tokens_out")) / 2
C = {"deepseek/deepseek-v4-flash": (0.09, 0.18), "deepseek/deepseek-v4.1-flash": (0.05, 0.48),
     "qwen/qwen4-35b-a3b": (0.06, 0.36), "openai/gpt-6-luna": (0.10, 0.50),
     "google/gemini-3.1-flash-lite": (0.25, 1.50), "mistralai/mistral-small-2603": (0.15, 0.60),
     "anthropic/claude-haiku-5.5": (0.10, 0.50)}
N = 350  # 200 practice + 150 held-out
tot1 = tot3 = 0
for m, (pi, po) in C.items():
    c1 = N * ((tin_plain + tin_rag) * pi + 2 * tout * po) / 1e6
    c3 = N * ((tin_plain + tin_rag) * pi + 2 * 3 * tout * po) / 1e6
    tot1 += c1; tot3 += c3
    print(f"  {m:32} ${c1:.3f} - ${c3:.3f}")
print(f"pilot 2 total ({len(C)} models, {N} questions, 2 routes): ${tot1:.2f} - ${tot3:.2f}")
