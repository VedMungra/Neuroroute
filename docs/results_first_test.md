# Results: first test split (superseded)

Kept unchanged as a record. This is the first design (XGBoost router, τ 0.85, checks skipped above 0.90, all chosen on 62 validation questions), run once on the first test split. The design was changed after this run, so these 62 questions became development data; the final numbers are in [results.md](results.md), on a fresh test split. See section 8 of [design-decisions.md](design-decisions.md).

Held-out test split, 62 queries, run on 2026-12-02. τ = 0.85, accept = 0.75. Latency is end-to-end, rebuilt from the recorded latency of each call.

**At accuracy statistically indistinguishable from the fixed pipeline (-3.2 points, McNemar p = 0.79), NeuroRoute cut cost by 4% but raised p95 latency by 400%.**

| Strategy | Accuracy | Avg cost per query | p50 latency | p95 latency | Large-model calls |
| --- | --- | --- | --- | --- | --- |
| Always small (gpt-oss-20b) | 53.2% | $0.000051 (₹0.0048) | 562 ms | 925 ms | 0% |
| Always large + RAG (fixed pipeline) | 82.3% | $0.000371 (₹0.0353) | 594 ms | 1968 ms | 100% |
| kNN router | 82.3% | $0.000184 (₹0.0175) | 564 ms | 1179 ms | 32% |
| NeuroRoute, router only (ablation) | 77.4% | $0.000178 (₹0.0169) | 613 ms | 1363 ms | 21% |
| NeuroRoute | 79.0% | $0.000356 (₹0.0338) | 681 ms | 9838 ms | 27% |
| Oracle (upper bound) | 93.5% | $0.000106 (₹0.0101) | 609 ms | 3014 ms | 5% |

## Significance

- McNemar exact test, NeuroRoute vs fixed pipeline: p = 0.791 (NeuroRoute only right: 6, fixed only right: 8).
- Cost saving vs fixed pipeline: 4.0% (bootstrap 95% CI -37.7% to 36.5%).
- p95 latency reduction: -399.8% (95% CI -993.1% to 30.1%).
- Expected calibration error: 0.143.

## Per category accuracy

| Strategy | current | doc | fact | math |
| --- | --- | --- | --- | --- |
| Always small (gpt-oss-20b) | 0% | 5% | 88% | 90% |
| Always large + RAG (fixed pipeline) | 0% | 75% | 100% | 100% |
| kNN router | 100% | 70% | 88% | 85% |
| NeuroRoute, router only (ablation) | 100% | 50% | 81% | 95% |
| NeuroRoute | 100% | 55% | 81% | 95% |
| Oracle (upper bound) | 100% | 80% | 100% | 100% |

## Route mix (NeuroRoute, final route)

| Route | Share |
| --- | --- |
| small | 34% |
| small_web | 26% |
| large_rag | 21% |
| small_rag | 13% |
| small_math | 3% |
| large | 2% |
| top_rag_web | 2% |

## Figures

![Cost vs accuracy](figures/first_test_cost_accuracy.png)

![Reliability diagram](figures/first_test_reliability.png)
