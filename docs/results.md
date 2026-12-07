# Results

Held-out fresh test split, 158 queries, run on 2026-12-02. τ = 0.80, accept = 0.75. Latency is end-to-end, rebuilt from the recorded latency of each call. Costs are model tokens only; web search fees are covered under *Web search fees*.

**Against the fixed pipeline, NeuroRoute was 9.5 points more accurate (McNemar p = 0.006) and 36% cheaper (95% CI 16% to 52%); p95 latency showed no clear change (95% CI -206% to 39% reduction).**

> **Scorer correction (5 December):** after publication, typographic characters (non-breaking hyphens, curly quotes, subscripts) were found to make some correct answers fail. Rescoring the stored answers of every strategy the same way: NeuroRoute 85.4%, fixed pipeline 76.6% (McNemar p = 0.013); without current events 83.6% against 85.7% (p = 0.55). The tables keep the original scoring.

> **Router v2 (live since 5 December):** the tables describe the benchmarked router (kNN on 310 practice questions). A router retrained on 1,000 practice questions (ExtraTrees with Platt calibration) scored 84.0% against 78.7% on 150 new held-out trivia, maths and document questions (McNemar p = 0.021), at $0.000208 per question; the fixed pipeline scores 88.7% on them at $0.000367. See docs/practice-1000.md.

> **Router v3 and web search strategy (live since 7 December):** this page measured router v1. Router v3, retrained with 150 easy everyday questions added, was measured end to end on 359 held-out questions: 89.7% against 86.1% for the fixed pipeline (McNemar p = 0.015) at 38% lower model cost (95% CI 31% to 45%); without current events a tie (89.1% against 89.7%) at 37% lower cost; easy questions 71% cheaper at 100%. Web search is now ranked by its fee, done once per request and limited to 30 a day. See experiments/router_v3/README.md.

| Strategy | Accuracy | Avg cost per query | p50 latency | p95 latency | Large-model calls |
| --- | --- | --- | --- | --- | --- |
| Always small (gpt-oss-20b) | 57.6% | $0.000047 (₹0.0044) | 578 ms | 908 ms | 0% |
| Always large + RAG (fixed pipeline) | 75.3% | $0.000380 (₹0.0361) | 571 ms | 1835 ms | 100% |
| NeuroRoute, router only (ablation) | 84.8% | $0.000166 (₹0.0158) | 593 ms | 1157 ms | 18% |
| NeuroRoute | 84.8% | $0.000242 (₹0.0230) | 607 ms | 1675 ms | 20% |
| Oracle (upper bound) | 92.4% | $0.000094 (₹0.0090) | 604 ms | 3265 ms | 1% |

## Significance

- McNemar exact test, NeuroRoute vs fixed pipeline: p = 0.006 (NeuroRoute only right: 21, fixed only right: 6).
- Cost saving vs fixed pipeline: 36.3% (bootstrap 95% CI 16.4% to 51.8%).
- p95 latency reduction: 8.8% (95% CI -205.7% to 38.7%).
- Expected calibration error: 0.044.

## Without current events

The fixed pipeline has no web search, so it cannot answer current-events questions. Leaving those out (140 questions):

| Strategy | Accuracy | Avg cost per query |
| --- | --- | --- |
| Always small (gpt-oss-20b) | 63.6% | $0.000047 |
| Always large + RAG (fixed pipeline) | 84.3% | $0.000374 |
| NeuroRoute, router only (ablation) | 82.9% | $0.000158 |
| NeuroRoute | 82.9% | $0.000233 |
| Oracle (upper bound) | 91.4% | $0.000079 |

- McNemar exact test, NeuroRoute vs fixed pipeline: p = 0.754 (NeuroRoute only right: 4, fixed only right: 6).
- Cost saving vs fixed pipeline: 37.6% (bootstrap 95% CI 14.9% to 55.5%).

## What the confidence checks added

Full NeuroRoute against the router-only ablation on the same 158 questions: the checks turned 0 wrong answers right and 0 right answers wrong, 4 questions escalated, and the cost rose by 46%.

## Web search fees

The costs above count model tokens only. Retrieval searches our own Qdrant index and costs nothing per question; web search calls Tavily, which charges per search. Tavily's free plan includes 1,000 searches a month; above that, pay-as-you-go is $0.008 per basic search (Tavily pricing, December 2026). At that rate:

| Strategy | Questions with a web search | Model cost per query | With search fees |
| --- | --- | --- | --- |
| NeuroRoute | 32 of 158 | $0.000242 | $0.001862 |
| NeuroRoute, router only (ablation) | 32 of 158 | $0.000166 | $0.001786 |
| Always large + RAG (fixed pipeline) | 0 of 158 | $0.000380 | $0.000380 |

The counts are lower bounds: a recent-news search that finds nothing is followed by an open-web search, and an escalation to the top rung searches again. Within the free plan, NeuroRoute is cheaper than the fixed pipeline; above it, NeuroRoute costs more per question, because the fixed pipeline never searches the web.

## Per category accuracy

| Strategy | current | doc | fact | math |
| --- | --- | --- | --- | --- |
| Always small (gpt-oss-20b) | 11% | 20% | 78% | 96% |
| Always large + RAG (fixed pipeline) | 6% | 72% | 82% | 98% |
| NeuroRoute, router only (ablation) | 100% | 70% | 82% | 96% |
| NeuroRoute | 100% | 70% | 82% | 96% |
| Oracle (upper bound) | 100% | 82% | 95% | 98% |

## Route mix (NeuroRoute, final route)

| Route | Share |
| --- | --- |
| small | 36% |
| small_rag | 24% |
| small_web | 20% |
| large_rag | 18% |
| large | 1% |
| small_math | 1% |

## Figures

![Cost vs accuracy](figures/cost_accuracy.png)

![Reliability diagram](figures/reliability.png)
