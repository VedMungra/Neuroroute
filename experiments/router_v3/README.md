# Router v3: learning that easy questions are easy (7 December 2026)

## The problem

On live traffic, router v2 sent "What is the capital of France?", "What is 17 times 23?" and
"hi" to the large model with documents, the most expensive route, and "Who wrote Romeo and
Juliet?" to web search. Its practice questions were TriviaQA (hard trivia), GSM8K (word
problems), SQuAD (passages) and current events; a short everyday question looked like none of
them. On 33 test questions asked through the dashboard, routing saved 1.3% of model cost.

## What changed

1. **150 easy everyday questions** added to the practice set: 110 well-known facts and 40 plain
   sums, written by hand with their accepted answers ([../easy_set/build.py](../easy_set/build.py)).
   51 more (36 facts, 15 sums) were held out before any model answered them.
2. **Oracle run** on the new questions (every question through every route), and the 150
   held-out test2 web answers re-run: the first time, the search quota was empty and they were
   answered without results.
3. **Router v3:** v2's method (per-route ExtraTrees with Platt calibration over bge-small
   embeddings and 11 signals) fitted on the 1,000 practice questions plus the 150 easy ones.
4. **Cost-aware policy** and the web search strategy in [../web_policy](../web_policy/README.md).

## Result, end to end

`end_to_end.py`: the live engine (router, answer checks, escalation, the cost-aware policy)
against the fixed pipeline (always the large model with documents) on 359 questions no router
was trained on. Costs are model tokens; searches are counted apart. Rows: `rows.jsonl`;
summary: [../../docs/live-router.json](../../docs/live-router.json).

| Held-out set | Questions | Fixed | Router v2 | **Router v3** | v3 lower cost (95% CI) |
| --- | --- | --- | --- | --- | --- |
| Easy everyday questions | 51 | 100% | 100% (5% *dearer*) | **100%** | **71%** (62 to 79) |
| test2: trivia, maths, documents | 150 | 89.3% | 87.3% | **86.7%** | **31%** (19 to 42) |
| fresh: first benchmark's set, 18 current events | 158 | 78.5% | 89.2% | **89.2%** | **36%** (25 to 46) |
| **All** | **359** | **86.1%** | **90.0%** | **89.7%** | **38%** (31 to 45) |

- v3 against the fixed pipeline: +3.6 points, McNemar p = 0.015 (19 questions only v3 got
  right, 6 only the fixed pipeline got right).
- By kind: current events 100% against 17%, facts 90% against 90%, maths 97% against 99%,
  documents 78% against 79%. **Without the 18 current-events questions it is a tie** (89.1%
  against 89.7%, p = 0.75) at 37% lower cost.
- v2 saved 13% (95% CI 3 to 22) on the same questions; v3 saves 38%, at the same accuracy
  (90.0% against 89.7%).
- The large model answered 42% of the questions (v2: 62%), 3.1% escalated, 8.4% used a web
  search. Median time 0.57 s against 0.51 s; the slowest 5% take 3.4 s against 1.1 s, the cost
  of checking and escalating (v2: 9.2 s).

Router-only (no checks or escalation) comparison on the same sets: `train_eval.py`,
`results.json`.

## Caveats

- **Held out from training, not from every decision.** No router was trained on these 359
  questions. The web policy (cost-aware order, no near-tie rule) was chosen after comparing it
  on test2 and fresh router-only; the easy set was untouched by any choice.
- **Easy questions are easy for every route.** The fixed pipeline also scores 100% there; the
  result is about cost, not accuracy.
- **Two kinds of question still go wrong:** live data that no search snippet holds ("What's the
  weather in Mumbai right now?") and news phrased unlike the 48 current-events questions ("the
  latest news about the stock market today" went to documents).
- One of the 900 easy practice cells (a web search for "What is the capital of Hungary?")
  failed repeatedly in the harness and counts as a miss in training.
- Scores use the strict scorer of the first benchmark, so answers right in other words count
  as wrong for every strategy alike.

## Cost

About $0.48 of model calls for this study and [../web_policy](../web_policy/README.md)
together, and about 350 web searches (free plan).
