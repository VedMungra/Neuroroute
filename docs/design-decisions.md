# Design decisions

## 1. Router labels come from an oracle run

Every training query went through every route offline (`neuroroute-eval oracle`). For each
(query, route) the label is 1 if that route's answer was correct. One classifier per route
predicts that probability; the policy picks the cheapest route at or above τ. The cheapest
correct route per query is the oracle, an upper bound on any router.

A classifier, not an LLM, makes the decision: it runs in milliseconds, costs nothing, gives the
same answer every time and can be retrained when prices or models change.

## 2. Confidence is checked after the answer, and calibrated

The small model is sampled three times; agreement between samples is the first signal. When the
combined score falls in the borderline band, Claude Haiku 5.5 (through OpenRouter) at low effort
is asked for the probability that the answer is correct. A different model family gives a more independent
second opinion than the same model checking itself. The weighted score is mapped to a
probability with isotonic regression, so "0.8 confident" means right about 80% of the time
(see the reliability diagram in `results.md`). The calibrator is fitted on all 310
development questions × 6 routes; the router signal inside the score is the out-of-fold
probability from cross-validation (section 3), because a router scoring questions it was
trained on looks more certain than it will be on new ones.

## 3. Check only when the router is unsure

Checking every answer made NeuroRoute more accurate than the fixed pipeline on validation
(90.3% vs 82.3%) but 31% more expensive: the two extra samples alone were 42% of the cost,
while escalation was rare (6 of 62 questions). The router already gives a probability of
success, so when it is at least `skip_above` for the chosen route NeuroRoute takes one
answer and returns it. Below that, the full check runs: samples, verifier in the borderline
band, escalation.

The first version chose the router (XGBoost), τ (0.85) and `skip_above` (0.90) on the 62
validation questions, and lost on the first test split: 79.0% against 82.3% for the fixed
pipeline at almost the same cost (section 8). 62 questions were too few to choose three
settings. Now all three come from 5-fold cross-validation on the 310 development questions
(`neuroroute-eval cv`, `docs/cv.md`), where every question is scored by a router that never
saw it. The kNN router had the lowest out-of-fold Brier score (0.150, against 0.164 for
XGBoost and 0.205 for logistic regression). τ = 0.80 is the cheapest threshold whose accuracy
stays within one point of the fixed pipeline: 79.7% against 79.0%, at $0.000164 against
$0.000373 per question. `skip_above` equals τ, so the router's pick is trusted whenever some
route reaches τ, and the checks run on the 12% of questions where none does.

## 4. Budget and reliability

Each request has a cost cap and a latency cap; a rung starts only if its estimated cost fits.
When the budget runs out, the best answer so far is returned with `low_confidence: true`. A
Redis token bucket limits total load across replicas. Every model call has a timeout, retries
with exponential backoff on retryable errors (429, 5xx, timeouts), and a circuit breaker per
provider that sends calls to the other provider (Groq ⇄ OpenRouter) while it is open.
OpenRouter only carries the requests; every routing decision is NeuroRoute's own.

## 5. Current events need today's date

A plain web search for "who won the most recent World Cup" in December 2026 returned four
pages about the 2022 final, and the model, which did not know the date, answered "Argentina,
2022" with 0.96 confidence. Now every web prompt states today's date, and questions with
recency words ("latest", "this year", "2026") search news from the past year first, falling
back to the open web when that finds nothing. The eval pins "today" in
`data/eval_date.txt` so replayed prompts stay identical across days.

## 6. Document answers: overlap or a short answer containing the gold

SQuAD gold answers are short spans; the models answer in short sentences. Token F1 alone
marked "He reneged on the surrender terms." wrong for the gold "reneged" (F1 0.33), which
would have taught the router that retrieval with the small model never works. A document
answer now also counts when it contains a gold span whole and is at most 10 words; the cap
stops a long list of guesses from passing. This rule was fixed after an 8-question trial on
the training split and before the full oracle run; no test answers had been seen.
`neuroroute-eval rescore` re-applies the scorers to saved answers without new model calls.

## 7. The baseline is fixed and honest

The fixed pipeline sends everything to the large model with retrieval. Both run on the same
fresh test split. τ is chosen by cross-validation as the cheapest value whose accuracy stays
within one point of the fixed pipeline. A McNemar test checks the accuracy difference, and a
paired bootstrap gives a 95% interval on the cost saving. A τ sweep draws the full
cost-accuracy curve, so the trade-off is visible, not just one point on it.

## 8. A fresh test set after the first one was seen

The first test split (62 questions) was run once, with the first design; that result is kept
unchanged in `results_first_test.md` (NeuroRoute 79.0% at $0.000356 per question, fixed
pipeline 82.3% at $0.000371, McNemar p = 0.79). The design changed after that run, so those
62 questions are no longer a fair test: they joined the development questions used for
cross-validation. The final numbers come from a second test split built afterwards
(`neuroroute-eval build-fresh`): 40 TriviaQA, 50 GSM8K and 50 SQuAD questions the first build
did not use (their 50 SQuAD passages are added to the index), and 18 new current-events
questions. The design was frozen in a commit before any model answered these questions:
`config/` holds the settings, and `models/frozen.sha256` holds the hashes of the trained
router and calibrator (`sha256sum -c models/frozen.sha256` checks them).

## 9. What the fresh test showed

Cross-validation predicted the router alone at 79.7% and $0.000164 per question; on the fresh
split it reached 84.8% at $0.000166, against 75.3% at $0.000380 for the fixed pipeline. The
prediction held. Most routes did slightly better on the fresh questions than on development
ones, while the fixed pipeline did worse on document questions (72% against 81%).

Two readings temper the headline. Most of the 9.5-point gain is current events, which the
fixed pipeline cannot answer without web search; on the other 140 questions the two are level
within noise, and NeuroRoute is 38% cheaper. And the confidence checks earned nothing here:
they ran on the questions where no route reached τ, escalated 4, changed no answer, and added
46% to the cost. On development data the checks had helped (section 3), but on fresh data the
router alone is the better trade. The frozen design is reported as it was; changing it now would
mean choosing on the test set. The evidence points to `skip_above` below τ, or no checks at all
in `auto` mode, as the next change, to be chosen by cross-validation and tested on new questions.

## Things deliberately left out

- **LiteLLM**: its PyPI package was compromised twice in 2026. The adapters are about 100 lines
  each (the official Groq and Anthropic SDKs, and plain httpx for OpenRouter), and dependencies
  are hash-locked with `uv`.
- **LangGraph**: the routing logic is the project; plain Python is easier to read and explain.
- **Celery, Kubernetes**: nothing needs a queue; the API is stateless and scales horizontally.
- **A retrieval-score feature for the router**: tried in cross-validation; document accuracy
  moved from 68% to 69%, not worth an index search before every routing decision.
