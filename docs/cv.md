# Router cross-validation

5-fold cross-validation on the 310 development questions (first build's train, validation and test splits; the fresh test split is not used). Accuracy is one answer from the chosen route, looked up in the oracle run; no model calls.

Fixed pipeline on the same questions: 79.0% at $0.000373 per query.

| Router | Out-of-fold Brier | τ | Accuracy | Avg cost per query | No route ≥ τ |
| --- | --- | --- | --- | --- | --- |
| logreg | 0.2048 | 0.95 | 78.4% | $0.000163 | 21% |
| xgboost | 0.1640 | 0.85 | 79.7% | $0.000153 | 7% |
| knn (chosen) | 0.1496 | 0.80 | 79.7% | $0.000164 | 12% |

Rule: lowest Brier picks the router; τ is the cheapest value whose accuracy stays within 1 point of the fixed pipeline. Full checks (samples, verifier, escalation) run only when no route reaches τ.
