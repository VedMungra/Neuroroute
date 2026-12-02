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
probability with isotonic regression fitted on the validation split, so "0.8 confident" means
right about 80% of the time (see the reliability diagram in `results.md`).

## 3. Check only when the router is unsure

Checking every answer made NeuroRoute more accurate than the fixed pipeline on validation
(90.3% vs 82.3%) but 31% more expensive: the two extra samples alone were 42% of the cost,
while escalation was rare (6 of 62 questions). The router already gives a probability of
success, so when it is at least `skip_above` (0.90) for the chosen route NeuroRoute takes one
answer and returns it. Below that, the full check runs: samples, verifier in the borderline
band, escalation. On validation, 52 of 62 questions took the one-answer path and accuracy
stayed at 90.3%, while cost fell to $0.000247 per question, 35% below the fixed pipeline.
0.90 was chosen on validation with a margin above τ (0.85); the test split checks it.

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
untouched test split. τ is chosen on validation as the cheapest value whose accuracy stays
within one point of the fixed pipeline. A McNemar test checks the accuracy difference, and a
paired bootstrap gives a 95% interval on the cost saving. A τ sweep draws the full
cost-accuracy curve, so the trade-off is visible, not just one point on it.

## Things deliberately left out

- **LiteLLM**: its PyPI package was compromised twice in 2026. The adapters are about 100 lines
  each (the official Groq and Anthropic SDKs, and plain httpx for OpenRouter), and dependencies
  are hash-locked with `uv`.
- **LangGraph**: the routing logic is the project; plain Python is easier to read and explain.
- **Celery, Kubernetes**: nothing needs a queue; the API is stateless and scales horizontally.
