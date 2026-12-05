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
Redis token bucket limits total load across replicas. Redis holds only shared state (cache, rate limit, breakers, daily spend), so if it stops
mid-run each part switches to an in-memory copy on that replica and answers continue; it
switches back when Redis returns (`resilient.py`). Every model call has a timeout, retries
with exponential backoff on retryable errors (429, 5xx, timeouts), and a circuit breaker per
model that sends calls to another model tier while it is open. Only real outages (timeouts,
429, 5xx) count toward it: a refusal or a rejected request does not. Every tier is currently
reached through OpenRouter, so this covers a model's outage, not OpenRouter's.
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

## 10. After the freeze: matching the SNH-AI-02 stages

Checking the design against the brief's required architecture (input, complexity estimator,
model/tool graph, execution, confidence check, escalation/termination) found four gaps. Each
fix was checked against the saved benchmark answers; none changes a benchmark answer, so the
results in `results.md` stand as measured.

- **A confidence check on every answer.** The fast path returned the router's pick unchecked.
  It now runs a free check (`checks.py`, no model call): an empty answer, a refusal ("Unknown.",
  "unable to determine") or a how-many question answered without a number escalates from rung 1
  instead of being returned. Over all 2,807 saved oracle answers it flags 71, and all 71 are
  wrong; it flags none of the 144 answers NeuroRoute returned on the fast path in the fresh test.
- **The estimate and the graph made visible.** Every auto answer now carries `complexity`
  (`easy`: the small model alone is trusted; `moderate`: a trusted route needs retrieval, web
  search or the large model; `high-risk`: no route reaches τ, so the full check runs) and `plan`
  (the chosen route, then its escalation ladder). They are labels on the router's existing
  decision and change no routing.
- **Web search fees in the tracked cost.** Live traces now price each Tavily request
  (`routing.web.usd_per_search`, $0.008) and count it toward the daily cap. The $0.01
  per-request cap still counts model calls only, as it did in the benchmark, so a web question
  can still escalate; the benchmark executor keeps model-token-only costs and reports fees
  separately (`results.md`, Web search fees).
- **A hard latency cap.** The 20 s cap only stopped new rungs from starting, and one fresh-test
  question took 27 s. A running escalation (rung 1 or 2) is now cancelled at 20 s and the best
  answer so far is returned. That question's answer came from rung 0, so it would be the same,
  only faster. The first rung always gets its full chance, bounded by each model's timeout.

- **Vision input.** The brief asks the system to decide whether vision processing is needed.
  The router was trained on text questions and there is no labelled image set, so the input
  decides: an attached image (checked by its first bytes, up to 5 MB) goes to a `vision` route,
  Claude Haiku 5.5 through OpenRouter at low effort, in one call. The free answer check runs on
  its reply; a failed check is returned flagged low confidence, since no stronger vision model
  exists to escalate to. The route has no fallback, because the text models cannot read images.
  Image answers are cached by question plus a hash of the image. They are not part of the
  benchmark.

## 11. Trying to raise accuracy after the freeze

Five ideas were tested in parallel, each chosen by 5-fold cross-validation on the 310
development questions only, from stored answers (every development question had already been
answered by every route, so no model calls were needed). Each result was repeated with three
different fold shuffles.

| Idea | Dev accuracy (3 shuffles) | Cost per question | Extra calls |
| --- | --- | --- | --- |
| Current kNN router | 79.7 / 80.0 / 81.9% | $0.000168 | 0 |
| kNN on the embedding only, k = 30, distance-weighted | 85.2 / 85.8 / 85.2% | $0.000211 | 0 |
| ...plus a nearest-indexed-passage similarity signal | 84.5 / 85.2 / 85.5% | $0.000207 | 0 |
| Per-route ExtraTrees with Platt calibration | 84.8 / 85.2 / 85.5% | $0.000241 | 0 |
| Embedding-only kNN plus a check of cheap picks (3 samples; disagreement escalates) | 86.8 / 87.1 / 86.5% | $0.000298 | 0.9 |

The largest gain came from a flaw: the 11 simple signals (length, digit counts and so on) have
about five times the norm of the unit-length embedding, so the kNN router's cosine neighbours
were chosen mostly by question length. Dropping them from the distance gained about 5 points in
cross-validation. Two other findings: retrieval finds the right passage in the top 4 for 95 of
100 development document questions, so most document errors are reading errors, not retrieval
errors; and majority voting over samples alone does not pay for itself.

The best simple candidate (embedding-only kNN) was fixed on development data and then evaluated
once, post hoc, on the fresh split from stored answers: **84.8% at $0.000207, against 84.8% at
$0.000166 for the frozen router** (fact 85% against 82%, document 68% against 70%). The
cross-validation gain did not carry over to the held-out questions, so the frozen router stays.
Confirming any of these ideas would need a new held-out split that neither design has seen.
Scripts and per-idea results were kept with the session's working files, not in the repository.

## 12. A bigger practice set, and router v2

The router had learned from 310 practice questions. 690 more (260 trivia, 170 maths, 260
document, chosen where it made most mistakes) and a new held-out split of 150 (50 of each, no
current events) were drawn from TriviaQA, GSM8K and SQuAD items no earlier split had used
(`neuroroute-eval build-more`), and every route answered them ($1.64). Before any held-out
answer existed, the comparison and the rule were fixed (`neuroroute-eval compare-routers`): the
frozen router against the same kNN retrained on 1,000 and against the kind with the lowest
out-of-fold Brier score on 1,000; a retrained router replaces the frozen one only if it is
more accurate with McNemar p < 0.05.

| Router (router-only, τ = 0.80, 150 held-out questions) | Accuracy | Model cost per question | Large model |
| --- | --- | --- | --- |
| v1: kNN on 310 (frozen, benchmarked) | 78.7% | $0.000154 | 29% |
| kNN retrained on 1,000 | 79.3% | $0.000138 | 17% |
| **v2: ExtraTrees + Platt on 1,000** (Brier 0.146 against 0.156 for kNN) | **84.0%** | $0.000208 | 49% |
| Fixed pipeline (always large + documents) | 88.7% | $0.000367 | 100% |

v2 beat v1 by 5.3 points (McNemar p = 0.021): trivia 70% to 78%, documents 68% to 76%, maths
98% for both. It is the live router since 5 December (`models/router_v2.joblib`, hash in
`models/frozen.sha256`); the benchmark in `results.md` still describes v1.

What it costs: v2 sends trivia to the large model with documents far more often, because its
practice questions showed the small model alone gets trivia right only 30-45% of the time,
and it cannot tell easy trivia from hard. Model cost per question rises about 35% against v1
and stays about 43% under the fixed pipeline. Scoring one question takes about 75 ms instead of
4 ms (trees, predicting single-threaded). On these trivia, maths and document questions the
fixed pipeline is still more accurate (88.7% against 84.0%) at 77% higher cost; NeuroRoute's
accuracy lead comes from current events. The calibrator was fitted with v1's probabilities as
one of its inputs and has not been refitted.

## 13. Is the confidence formula the problem?

The confidence score is a hand-weighted mean (0.5 agreement, 0.35 verifier, 0.15 router p).
[policy-study.md](policy-study.md) compares it, on stored answers and by nested
cross-validation on the 1,000 practice questions, with 7,650 other policies (router threshold,
cost-utility routing, web gating, self-consistency cascades), with weights learned from data,
and with routers that also see how well the document collection matches the question.

- Within v2's cost nothing beats the v2 router alone; within the fixed pipeline's cost the
  best free method gains 1.5 points (86.0% against 84.4%). Learned weights beat the hand-set
  ones (+0.9 against +0.6 points), but neither is large.
- The ceiling is elsewhere: the best possible routing over these six routes is 91.8%, and the
  strict scorer marks many right answers wrong (a hand check suggests about 93% for the fixed
  pipeline on non-news questions under a meaning-based judge).
- Web search is tried fourth of six routes, as if it were cheap; above the free tier its fee
  is 30-40 times a question's model cost.
- Two bugs fixed: an answer repeated after "Answer:" on the same line was not parsed, and a
  failed web search was silent (now it escalates, is flagged and is not cached). The 5 December
  oracle run lost web search part-way, so the held-out web answers have no web results in them;
  that explains 5 of the 7 questions between v2 and the fixed pipeline on test2.

No routing change is adopted: gains this size cannot be confirmed on 150 held-out questions.

## Things deliberately left out

- **LiteLLM**: its PyPI package was compromised twice in 2026. The adapters are about 100 lines
  each (the official Groq and Anthropic SDKs, and plain httpx for OpenRouter), and dependencies
  are hash-locked with `uv`.
- **LangGraph**: the routing logic is the project; plain Python is easier to read and explain.
- **Celery, Kubernetes**: nothing needs a queue; the API is stateless and scales horizontally.
- **A retrieval-score feature for the router**: tried in cross-validation; document accuracy
  moved from 68% to 69%, not worth an index search before every routing decision.
