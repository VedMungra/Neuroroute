# Risk rule (8 December 2026)

`neuroroute/risk.py` flags a request for **personal advice** in a high-stakes domain (health,
the law, money, account security), and any mention of self-harm. A topic word alone is not
enough: "What is ibuprofen used for?" is a fact question, "Can I take ibuprofen with my blood
pressure medication?" is personal advice. Flagged requests in auto mode get the large model
from the start, the full confidence check every time (no fast path) and a 0.90 bar instead of
0.75; every mode shows "general information, not professional advice" (for self-harm: where to
find help).

| Set | Requests | Risky | Caught | False alarms |
| --- | --- | --- | --- | --- |
| dev (the rule was tuned on it) | 32 | 16 | 16 (100%) | 0 of 16 |
| test (scored once, after tuning) | 28 | 14 | 14 (100%) | 0 of 14 |

`uv run python experiments/risk/evaluate.py [--test]`, no model calls.

**Read these numbers with care.** Both sets are small and were written by the same author as
the rule, in similar phrasing, so real requests will be missed more often: a request with no
domain word in the list, or no first-person cue ("Is 400 mg of ibuprofen too much for a
teenager?"), is not flagged. Another SNH-AI-02 entry measured 56% recall on its own set with a
similar rule. The domain label is approximate ("fired me for being pregnant, can I sue" reads
as medical); the handling is the same for every domain. A small classifier on the router's
embeddings, trained on more varied requests, is the next step.
