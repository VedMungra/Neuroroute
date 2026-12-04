# More practice questions: does the router get better?

The router learns from practice questions that every route has answered. This compares the frozen router (310 practice questions) with routers retrained on 1000, on 150 new held-out questions (test2) that none of them saw. Router-only accuracy and model cost at τ = 0.80, from stored answers.

The candidates and the rule were fixed before any held-out answer existed: a retrained router replaces the frozen one only if it is more accurate with McNemar p < 0.05.

| Router | Accuracy | Model cost per question | Large-model share | McNemar vs frozen |
| --- | --- | --- | --- | --- |
| Frozen router (kNN, models/router_v1.joblib) | 78.7% | $0.000154 | 29% | – |
| kNN retrained on 1000 | 79.3% | $0.000138 | 17% | p = 1.000 |
| CV choice (extratrees) retrained on 1000 | 84.0% | $0.000208 | 49% | p = 0.021 |
| Fixed pipeline (always large_rag) | 88.7% | $0.000367 | 100% | – |

Best possible routing on these questions (oracle): 93.3%.

Per category: Frozen router: doc 68%, fact 70%, math 98%; kNN retrained on 1000: doc 72%, fact 68%, math 98%; CV choice: doc 76%, fact 78%, math 98%.

Out-of-fold Brier score of each router kind on the larger practice pool: knn 0.1557, knn_emb 0.1572, extratrees 0.1459; chosen: extratrees.

**Decision: adopt the retrained router.**
