# 1,000 more unseen questions (8 December 2026)

333 TriviaQA, 333 GSM8K and 334 SQuAD questions that no earlier split used (`build.py`, seed
20261208), run end to end through the live system (router v3, checks, escalation) and the
fixed pipeline (large model + documents) by `run.py`. The document questions' own passages are
added to the existing ones in an in-memory index. Costs are model tokens; web searches are
counted apart. Rows: `rows.jsonl`; summary: `results.json` (also `docs/thousand.json`).

NeuroRoute 83.6% against 84.7% (McNemar p = 0.14, a tie) at 27.9% lower model cost (95% CI 23%
to 33%). By the route the router chose first, both pipelines on the same questions:

| Route | Questions | NeuroRoute | Fixed | Model cost |
| --- | --- | --- | --- | --- |
| Small | 339 | 93.8% | 95.3% | 86% lower |
| Small + documents | 122 | 72.1% | 79.5% | 22% lower |
| Small + web | 29 | 79.3% | 75.9% | about the same |
| Large | 73 | 93.2% | 93.2% | 52% lower |
| Large + documents | 437 | 77.6% | 77.1% | 19% higher |

Most of the saving is maths on the small model; most of the lost accuracy is small + documents.
The run cost $0.46 of model calls.
