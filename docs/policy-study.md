# Is there a better rule than 0.5 · agreement + 0.35 · verifier + 0.15 · router p?

A study of routing, confidence and escalation methods, 5 December 2026. It uses only answers
already stored (every route on 1,000 practice questions and 150 held-out ones), so it called no
model and cost nothing. Scripts: [experiments/policy_study](../experiments/policy_study).

## Short answer

- **The weighting is not what holds accuracy back.** 7,650 policies from five families, and
  learned models in place of the hand-set weights, were compared by nested cross-validation.
  Within v2's cost nothing beats the v2 router alone. Within the fixed pipeline's cost the best
  free method gains **+1.5 points** (85.8–86.0% against 84.4%), for about 40% more model cost.
- **No routing rule over these six routes reaches 90% on the strict scorer.** Even the best
  possible routing (an oracle that knows which route is right) reaches 91.8% on the practice
  set. In 82 of the 151 questions the v2 router gets wrong, no route gets them right.
- **The strict scorer counts many right answers as wrong.** In a hand check of 50 random
  "wrong" answers from the large model with documents, about 20 of 25 document answers and 8 of
  25 trivia answers were right in meaning ("Men." for *males*, "1.6 million years old" for
  *1.6-million-year-old*, "2–100" for *two to a hundred*). That points to roughly 93% for the
  fixed pipeline on non-news questions under a meaning-based judge (a rough estimate from 50
  answers; it needs a proper judged run). It applies to every method alike, so comparisons
  stand; absolute numbers are understated.
- **Two product bugs and one data defect turned up**, and the bugs are fixed (below).

## Data and protocol

- Practice set: 1,000 questions (340 trivia, 270 maths, 360 documents, 30 current events),
  each answered by all six routes; small-model routes have three samples each.
- Router probabilities are out-of-fold (ExtraTrees, the v2 recipe), for three fold shuffles.
- Every method chooses its settings on four folds under a cost budget and is scored on the
  fifth (nested cross-validation), so a method cannot win by being tuned on the questions it
  is scored on. Gains are paired against v2 router-only (τ = 0.80) on the same questions,
  averaged over the three shuffles; "se" is the standard error of that paired gain.
- Cost is model tokens per question, as in the benchmark. Web search fees are shown apart.
- What could not be simulated: the verifier (its scores were not stored), and rungs whose
  answers were not stored (large model with web search or calculator, the top model). A large
  pick therefore never escalates in the simulation.

## Results (practice set, nested cross-validation, strict scorer)

| Method | Cost budget | Accuracy | Model cost per question | Web share | Gain vs v2 (se) |
| --- | --- | --- | --- | --- | --- |
| v2 router alone, τ = 0.80 (live) | – | 84.4% | $0.000254 | 11.6% | – |
| Fixed pipeline (large + documents) | – | 82.5% | $0.000378 | 0% | – |
| Router threshold, re-tuned | fixed | 84.0% | $0.000283 | 7.2% | −0.4 (0.3) |
| Utility rule: argmax p − λ · cost | fixed | 84.5% | $0.000299 | 6.5% | +0.1 (0.4) |
| Self-consistency cascade (samples disagree → escalate) | fixed | 84.7% | $0.000361 | 10.8% | +0.3 (0.4) |
| Current weighted formula (agreement + router p) | fixed | 85.1% | $0.000370 | 9.1% | +0.6 (0.4) |
| **Learned deferral** (logistic model in place of the weights) | fixed | 85.3% | $0.000363 | 9.9% | +0.9 (0.3) |
| **Retrieval-match router features** | v2 | 85.5% | $0.000233 | 19.6% | +1.1 (0.4) |
| Retrieval features + learned deferral | fixed | 86.0% | $0.000378 | 17.5% | +1.5 (0.5) |
| Retrieval features + learned deferral, web last | fixed | 85.8% | $0.000354 | 10.1% | +1.4 (0.5) |
| Best of any family, no budget | none | 86.1% | $0.000465 | 13.1% | +1.7 (0.5) |
| Majority vote across routes (best committee) | – | 82.9% | $0.000937 | – | worse |
| Oracle: best route for each question | – | 91.8% | – | – | – |

What the families are:

- **Learned deferral.** After the router's pick answers, a logistic model estimates the chance
  the answer is right from the router's probabilities, the samples' agreement and simple
  answer features (numeric, length, empty). The engine escalates when the escalation target's
  router p beats that estimate by a margin chosen under the budget. It is the current formula
  with its weights learned from data and an explicit cost trade-off, and it does better than
  the hand-set weights (+0.9 against +0.6). A boosted-tree version did no better (+0.6 to +0.8).
- **Retrieval-match features.** The router does not know whether the document collection
  matches the question. Adding the top passage scores (dense cosine, its gap to the next ones,
  and a BM25 score) helps it tell trivia (top cosine 0.58 on average) from document questions
  (0.74). It routes more trivia away from large + documents, which on trivia is no more
  accurate than the large model alone (82% for both) at twice the cost.
- **Why committees fail.** The routes make correlated mistakes, and free-text document answers
  rarely match word for word, so voting adds cost without accuracy.

## Web search fees change the picture

Tavily is free for 1,000 searches a month, then $0.008 a search: 30 to 40 times the model cost
of a question. Above the free tier the live configuration (web on 11.6% of practice
questions) costs about $0.0012 a question in total, three times the fixed pipeline. Most of
the retrieval features' extra accuracy comes from sending more trivia to web search (19.6%),
which is accurate on trivia (86%) but carries the fee.

Routes are tried cheapest first in the order of `config/routing.yaml`, where web search sits
fourth, as if it were cheap. Trying it last (only when no other route is likely enough to be
right) cuts web use to 5.6% and total cost with fees by 40%, for 0.4 points of accuracy.

## Retrieval is not the bottleneck

For document questions the passage the question was written from is among the 4 retrieved in
94.2% of cases (BM25: 95.3%; dense with titles plus BM25: 96.1%). When it is there, the large
model answers 83.8% right; when it is missing, 19%. Perfect retrieval would add about half a
point overall.

## Bugs and a data defect found on the way

- **Answers written twice were not parsed (fixed).** Models sometimes end with the answer
  repeated on the same line: "South Carolina is the Palmetto State. Answer: South Carolina."
  The parser only looked for "Answer:" at the start of a line, so users saw the whole sentence
  and the scorer judged it as a long answer. 30 of 7,848 stored answers had this; with the fix
  10 of them become right and none become wrong.
- **A failed web search was silent (fixed).** When a search failed (for example when the
  monthly quota is used up) the route answered without web results, at full confidence, and
  the answer could be cached. Now a failed or empty search counts as a failed check: the
  engine escalates, the answer is flagged low confidence with the reason, it is not cached, and
  the evaluation records the cell as an error so it is run again.
- **The 5 December oracle run lost web search part-way (data defect, not yet repaired).** The
  quota ran out during the run: the web route's answers for 149 of the 150 held-out questions (test2)
  and for 66% of the 260 new practice document questions have no web results in them. Neither
  run reported an error, which is the silent failure above. On test2 the v2 router sent 14
  trivia questions to web search; it got 9 right there, the fixed pipeline 14. That explains 5
  of the 7 questions between v2 (84.0%) and the fixed pipeline (88.7%); without those 14
  questions it is 86.0% against 87.5%. The v2-against-v1 comparison is not affected in its
  direction (both routers ran against the same answers), but both are understated.

## Decision

- Keep v2 as the live router; apply the two bug fixes.
- Do not adopt the routing and escalation changes yet: gains of 1 to 1.5 points cannot be
  confirmed on 150 held-out questions (the rule fixed before the study needs McNemar p < 0.05
  on held-out data), and test2's web answers must be repaired before any held-out comparison
  of methods that use web search.

## What could reach 90%

1. **Judge answers by meaning.** Grade every answer the strict scorer marks wrong with a model
   judge from a different family (Claude Haiku 5.5, about $0.35 for the roughly 3,000 answers),
   and check a random 100 of its verdicts by hand. Report both scores.
2. **A stronger model where the router is unsure.** Claude Haiku 5.5 costs less per token
   through OpenRouter ($0.10 / $0.50 per million) than the large model ($0.33 / $0.71). Its
   answers with and without documents on the 1,150 questions (about $0.50) would show whether
   it should be an escalation target or replace a tier.
3. **Repair test2's web answers**, then rerun this study with the new routes and judged
   scores, fix the winner in writing, and test it once on the held-out questions.

These need new model calls (about $1.20 in total, plus about 320 Tavily searches) and are not
run without approval.
