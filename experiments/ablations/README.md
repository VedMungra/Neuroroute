# What each part contributes (8 December 2026)

`run.py` switches off one part at a time on the held-out questions (test2, fresh, easy_test)
and looks up, in the stored oracle run, the answer each variant would have given: router v3,
the live cost-aware policy, router only (one answer, no checks). The full system's row is the
end-to-end run of router v3 (checks and escalation on, `experiments/router_v3/rows.jsonl`). No
model calls. Accuracy with its 95% Wilson interval; cost is model tokens per question;
searches at $0.008 each come on top.

| Variant | Accuracy (95% CI) | Model cost | Searches /100 |
| --- | --- | --- | --- |
| **NeuroRoute, full** (checks and escalation) | **89.7%** (86.1–92.4) | $0.000222 | 8.4 |
| NeuroRoute, router only | 88.5% (84.8–91.4) | $0.000189 | 7.3 |
| without web search | 84.1% (79.9–87.5) | $0.000188 | 0 |
| without retrieval | 76.5% (71.9–80.6) | $0.000127 | 39.7 |
| without the calculator | 88.5% (84.8–91.4) | $0.000189 | 7.3 |
| without the small model | 84.4% (80.2–87.8) | $0.000254 | 0 |
| without cost-aware order (search fee ignored) | 87.7% (83.9–90.7) | $0.000184 | 15.6 |
| fixed pipeline (always large + documents) | 84.9% (80.8–88.3) | $0.000364 | 0 |
| always the small model | 65.4% (60.3–70.1) | $0.000045 | 0 |
| perfect router (cheapest route that was right) | 94.4% (91.5–96.4) | $0.000080 | 5.3 |

What it says:

- **Retrieval is the biggest part:** without it accuracy falls 12 points, and the router sends
  40 in 100 questions to web search instead.
- **Web search is worth 4.4 points,** almost all of them current events.
- **The small model is worth both accuracy and money:** without it, 4.1 points lower and 34%
  dearer. Small routes with a tool (documents, web) answer many questions as well as the large
  model.
- **The calculator route changes nothing:** router v3 never picks it, because the small model
  alone solves the everyday sums. It stays available as a forced mode.
- **Cost-aware order halves the searches** (7.3 against 15.6 per 100) for 0.8 points; at the
  paid rate that saves about $0.0007 a question, three times the model cost.
- **Checks and escalation add 1.2 points for 17% more cost.**
- **Saving captured:** against the fixed pipeline, a perfect router would save $0.000284 a
  question; NeuroRoute captures 62% of that router-only and 50% with checks and escalation.

Notes: 358 questions for the stored-answer rows (one easy question's web answer is missing),
359 for the full system's row. The fixed pipeline scores 84.9% here and 86.1% end to end:
the oracle stores the first sample of each route, the end-to-end run answered afresh.
