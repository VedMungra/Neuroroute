# Policy study: routing, confidence and escalation from stored answers

The write-up is [docs/policy-study.md](../../docs/policy-study.md). Everything here reads
answers already in `data/oracle.jsonl`; nothing calls a model. Run from the repository root:

```powershell
$env:PYTHONPATH = "experiments/policy_study"
uv run --extra eval python experiments/policy_study/build.py      # dev/test arrays, out-of-fold router probs (~10 min)
uv run --extra eval python experiments/policy_study/search.py     # 7,650 policies, nested CV, five budgets
uv run --extra eval python experiments/policy_study/learned.py    # learned deferral (logistic, boosted trees)
uv run --extra eval python experiments/policy_study/retfeat.py    # retrieval-match router features (~20 min)
uv run --extra eval python experiments/policy_study/combo.py      # the best free combinations
uv run --extra eval python experiments/policy_study/feeorder.py   # route order with web search fees
uv run --extra eval python experiments/policy_study/committee.py  # majority vote across routes
uv run --extra eval python experiments/policy_study/recall.py     # retrieval recall for document questions
uv run --extra eval python experiments/policy_study/rescore_fixes.py  # what the parse fix changes
```

| File | What it does |
| --- | --- |
| `build.py` | Per question and route: each sample's correctness, canonical answers, cost; router probabilities out of fold for three fold shuffles (practice set) or from router v2 (held-out set). Writes `dev.npz`, `test.npz` and their `_meta.json` (not committed). |
| `sim.py` | Loads them; agreement and majority answers exactly as the engine computes them. |
| `search.py` | Router threshold, utility rule, web gating, self-consistency cascades and the weighted formula, chosen on four folds under a cost budget and scored on the fifth. |
| `learned.py` | Learned deferral: a model of "is this answer right" in place of the hand-set weights. |
| `retfeat.py` | Retrains the router with retrieval-match features (writes `P_retfeat.npz`). |
| `combo.py` | Router features × route order × learned deferral, nested. |
| `feeorder.py` | Route order with web search last, and cost with the search fee. |

`dev` is the 1,000 practice questions (dev+), `test` the 150 held-out ones (test2). The held-out
web answers were made while the search quota was used up (see the write-up), so methods that
use web search must not be compared on `test` until those answers are redone.
