# Scorers and models: how close is NeuroRoute to 90%?

Done on 5 December 2026, after the [policy study](policy-study.md). Section 1 and the price
analysis re-read answers already stored in `data/oracle.jsonl`, plus OpenRouter's public price
list (fetched the same day, no key). The provider check in section 2 was run on 6 December, with
approval, for $0.0465. Scripts are in [experiments/scorer_study](../experiments/scorer_study/README.md)
and [experiments/provider_check](../experiments/provider_check/README.md).

## Short answer

- **The strict scorer hides about 3 points of correct answers, and a meaning-based reading
  about 3 more.** A rule-based fair scorer (below) raises router v2 from 84.4% to 87.4% on the
  practice set, and the fixed pipeline on the held-out set from 88.7% to 92.0%. Reading every
  answer still marked wrong puts v2 at about 91% on the practice set and 89% to 90% on the
  held-out set by meaning.
- **Retraining the router on fair labels changes nothing** (87.0% against 87.4%; equal on the
  held-out set). The scorer changes the measurement, not which route is best.
- **The same models cost about 82% less on another provider, measured, but they are 3 to 7
  times slower.** The config pins gpt-oss-20b and gpt-oss-120b to Groq, the most expensive
  provider of gpt-oss-120b on OpenRouter. Re-run through DeepInfra (bf16) on the 150 held-out
  questions, router v2's model cost fell from $0.208 to $0.037 per 1,000 questions at the same
  accuracy within noise (84.7% against 84.0% strict, 85.3% against 86.7% fair), but its median
  latency rose from 0.53 s to 1.66 s and p95 from 1.0 s to 4.4 s. Spending the savings on the
  large model more often does not raise accuracy (simulated below). Groq stays the default;
  the same models on DeepInfra are available per request as the "economy" serving profile.
- **Better models need a measurement, not a guess.** Most cheap models listed today were
  released after the models used here, and public scores for them are thin. A pilot on our own
  questions costs about $1 to $2 (below). It is not run without approval.

## 1. The scorer

### What the strict scorer gets wrong

Reading the answers the strict scorer marks wrong showed these patterns. The quoted answers are
the models' own, and each is right:

| Pattern | Answer | Gold |
| --- | --- | --- |
| Hyphens are deleted, gluing words together | "second‑ and third‑run movies" | "second and third run movies" |
| Number words against digits | "3", "about 300 years" | "three", "three hundred years" |
| Ranges | "1960–2000" | "between 1960 and 2000" |
| Plurals | "tax exemption" | "tax exemptions" |
| Acronyms | "alternating current", "United Methodist Church" | "AC", "UMC" |
| A full sentence around the right answer | "A baby marsupial is called a joey." | "Joey" |
| The answer written twice (stored before the parser fix) | "Sugarloaf Mountain. Answer: Sugarloaf Mountain." | "Sugarloaf" |
| Scale words in maths | "$1.45 million" | 1450000 |

The hyphen rule follows the SQuAD convention of deleting punctuation. That is fine when both
sides are hyphenated the same way, but it turns "third‑run" into "thirdrun" when the gold
answer says "third run".

### The fair scorer

[`fair.py`](../experiments/scorer_study/fair.py) accepts every answer the strict scorer accepts,
plus these rules: split hyphens and slashes, numbers as digits ("a million" → 1000000), ranges as
"X to Y", plural endings removed, acronyms, the gold answer inside a longer answer of up to 15
words, and scale words and parentheses in maths. For document questions, every number in the
gold answer must also appear in the answer.

Two rules were tried and **rejected after reading what they flipped**:

- **F1 cut at exactly two-thirds** (the strict cut of 0.67 excludes 2 of 3 words). It passed
  "2005–2009" for "2005–2010" and "Sky Q Router" for "Sky Q Hub".
- **One-letter spelling variants.** It passed "Eleanor Fagan" for a question asking that
  singer's stage name (Billie Holiday), because TriviaQA lists the real name as an alias.

### Checked by reading

I (Claude, in this session) read every one of the 100 distinct answers the fair scorer changes
from wrong to right. 94 are right, 5 are arguable and 1 is wrong ("a stylized fish, often a
mullet (star)" for a heraldic star). The rules never turn a right answer wrong. The readings are
in [`labels.json`](../experiments/scorer_study/labels.json) so they can be checked and reused.
They are one reader's judgement, not a human panel.

The rules change 134 of the 6,900 stored answers (dev+ and test2, all six routes). Without each
rule the scorer loses: answers inside longer answers 49, hyphens 27, numbers 22, plurals 20,
acronyms 4, ranges 4, re-parsing 4, maths scale words 3.

### Results

Router v2 is router-only at τ = 0.8, with out-of-fold probabilities on the practice set
(average of three fold shuffles; the "by meaning" column uses the first shuffle).

| | Strict | Fair rules | By meaning (my reading) |
| --- | --- | --- | --- |
| v2, practice set (1,000) | 84.4% | 87.4% | 91.1% (92.0% counting arguable answers) |
| Fixed pipeline, practice set | 82.5% | 85.4% | 89.3% (90.3%) |
| Fixed pipeline, practice set without news | 85.1% | 88.0% | 92.1% (93.1%) |
| v2, held-out test2 (150) | 84.0% | 86.7% | 89.3% (90.0%) |
| Fixed pipeline, held-out test2 | 88.7% | 92.0% | 94.0% (94.7%) |
| Best possible routing, practice set | 91.8% | 93.5% | |

"By meaning" adds the answers I read as right among all those the fair scorer still marks
wrong: 124 for v2 and 146 for the fixed pipeline on the practice set, 20 and 12 on test2.

For the held-out set, 5 of v2's 15 real errors are web-route answers made while the search
quota was used up (see the policy study), so v2's held-out figure is a floor.

### What is left

Of v2's 80 real errors on the practice set:

| Where | Errors |
| --- | --- |
| Document questions, large model with documents (wrong passage or ambiguous question) | 23 |
| Trivia, large model with documents (the model does not know) | 19 |
| Maths sent to the small model | 19 |
| Trivia, small model with web search | 7 |
| News, no web search | 4 |
| Other | 8 |

The maths errors are not a routing slip. On those questions the calculator route does no better
than the plain small model (91.3% against 92.4%), and only the large model does better (95.4%).

### Router retrained on fair labels

The fair scorer changes 105 of the 6,000 training labels. An ExtraTrees router trained on them
(out of fold, three shuffles) scores 87.0% against v2's 87.4% at slightly lower cost, and the
same 86.7% on test2. No gain, so v2 stays.

### Recommendation

Report the fair score next to the strict one. Keep the strict score as the headline so earlier
results stay comparable. For meaning, use a model judge from another family (Claude Haiku 5.5)
and check its verdicts against `labels.json` before trusting it.

## 2. Models and providers

### Same models, cheaper provider

Prices on OpenRouter on 5 December 2026, USD per million tokens (input / output):

| Provider | gpt-oss-20b | gpt-oss-120b | Precision |
| --- | --- | --- | --- |
| **Groq (pinned in `config/models.yaml`)** | **0.17 / 0.36** | **0.33 / 0.71** | not stated |
| DeepInfra | 0.03 / 0.14 | 0.037 / 0.17 | bf16 (unquantized) |
| Google Vertex | – | 0.09 / 0.36 | not stated |
| Amazon Bedrock | 0.07 / 0.30 | 0.15 / 0.60 | not stated |
| Cerebras | – | 0.35 / 0.75 | fp16 |

The stored token counts, repriced (they reproduce the stored Groq costs exactly):

| | Groq (now) | DeepInfra |
| --- | --- | --- |
| Small tier cost | 100% | 23% |
| Large tier cost | 100% | 17% |
| v2 per 1,000 questions | $0.254 | $0.046 |
| Fixed pipeline per 1,000 questions | $0.378 | $0.064 |

Web search fees ($0.008 a search after Tavily's free 1,000 a month) are unchanged, so they
would dominate the total.

Caveats:
- **Accuracy can differ by provider** even for the same weights. In 2025, Artificial Analysis
  re-ran gpt-oss-120b's AIME 2025 score per provider: DeepInfra scored 93.3% and Groq 86.7%
  until fixes ([Simon Willison](https://simonwillison.net/2025/aug/15/inconsistent-performance/)).
  Artificial Analysis also publishes a per-endpoint accuracy index for this model
  ([providers page](https://artificialanalysis.ai/models/gpt-oss-120b/providers)).
- **Groq is chosen for speed.** The timeouts (20 s small, 40 s large) and the dashboard's
  latency figures need re-checking on a slower provider.

So a switch needed a check first.

### Measured: the same models on DeepInfra (6 December)

The 150 held-out questions went through every route except web search, with both models pinned
to OpenRouter's `deepinfra/bf16` endpoint and no fallback. DeepInfra served all 1,628 calls,
with no errors, for $0.0465. Cost per question includes the three samples on small routes, as
the oracle bills them; latency is per route call.

| Route | Accuracy, fair (Groq → DeepInfra) | McNemar p | Cost per question (Groq → DeepInfra) | p50 latency | p95 latency |
| --- | --- | --- | --- | --- | --- |
| small | 64.0% → 59.3% | 0.04 | $0.000158 → $0.000045 | 0.55 → 1.48 s | 0.75 → 4.2 s |
| small_math | 37.3% → 36.7% | 1.00 | $0.000254 → $0.000073 | 0.60 → 2.2 s | 1.1 → 6.8 s |
| small_rag | 79.3% → 78.7% | 1.00 | $0.000483 → $0.000094 | 0.61 → 1.2 s | 0.93 → 4.0 s |
| large | 73.3% → 72.7% | 1.00 | $0.000187 → $0.000044 | 0.56 → 3.0 s | 1.2 → 10.0 s |
| large_rag | 92.0% → 91.3% | 1.00 | $0.000367 → $0.000053 | 0.50 → 2.3 s | 1.1 → 6.8 s |

With the strict scorer the picture is the same (large_rag 88.7% → 90.7%, small 61.3% → 57.3%).
The small route is the only difference beyond noise: 8 questions right only on Groq, 1 right
only on DeepInfra, spread over trivia, maths and documents. Different serving stacks give
slightly different answers at temperature 0.

| On the 150 held-out questions | Accuracy strict / fair | Cost per question | p50 / p95 latency |
| --- | --- | --- | --- |
| Router v2, Groq (live) | 84.0% / 86.7% | $0.000208 | 0.53 / 1.0 s |
| Router v2, DeepInfra | 84.7% / 85.3% | **$0.000037** | 1.66 / 4.4 s |
| Fixed pipeline, Groq | 88.7% / 92.0% | $0.000367 | 0.50 / 1.1 s |
| Fixed pipeline, DeepInfra | 90.7% / 91.3% | $0.000053 | 2.3 / 6.8 s |

Router v2 keeps its web-route answers from Groq (that route was not re-run).

**Decision: Groq stays the default, and DeepInfra becomes a choice.** The saving is real (82%
for router v2, 86% for the fixed pipeline) and accuracy holds, but the challenge's own examples
budget 120 ms to 2.5 s per request, and DeepInfra's median for a single route call is already
1.2 to 3 s, with p95 up to 10 s. The full engine also stops escalating at 20 s per request,
which slower calls would reach more often. So both are kept as serving profiles, chosen per
request (`"profile"` in `/v1/answer`, the **Serving** toggle in the Playground): **fast** (the
default, Groq) for people waiting on an answer, **economy** (`small_economy` and
`large_economy` in `config/models.yaml`, DeepInfra bf16) for batch work where cost matters more
than waiting. Routing, tools, confidence checks, the escalation ladder and fallbacks are the
same in both; each profile has its own cache entries and circuit breakers, and the trace marks
the profile and upstream host of every model call.

Cheaper tokens also shrink what routing saves in absolute terms: on DeepInfra the router saves
$0.000016 per question against the fixed pipeline (30%), against $0.000159 (43%) on Groq.

### Spending the savings does not buy accuracy

At DeepInfra prices, the router could send far more questions to the large model for the same
money. Simulated with τ chosen on four folds and scored on the fifth:

| Prices | Budget | Accuracy (fair) | Cost per question | Large model share |
| --- | --- | --- | --- | --- |
| Groq | v2's | 87.4% | $0.000254 | 58% |
| DeepInfra | v2's at Groq prices | 87.2% | $0.000049 | 68% |
| DeepInfra | v2's at DeepInfra prices | 87.4% | $0.000046 | 58% |

Raising τ sends more questions to the large model without raising accuracy, so τ = 0.8 is
already right. The models set the ceiling.

### Newer and cheaper models

Some text models on OpenRouter today, cheaper per token than gpt-oss-120b on Groq:

| Model | On OpenRouter since | Price (in / out) |
| --- | --- | --- |
| deepseek/deepseek-v4-flash | Apr 2026 | 0.09 / 0.18 |
| deepseek/deepseek-v4.1-flash | Sep 2026 | 0.05 / 0.48 |
| qwen/qwen4-35b-a3b | 4 Dec 2026 | 0.06 / 0.36 |
| openai/gpt-6-luna | Sep 2026 | 0.10 / 0.50 |
| mistralai/mistral-small-2603 | Mar 2026 | 0.15 / 0.60 |
| google/gemini-3.1-flash-lite | May 2026 | 0.25 / 1.50 |
| anthropic/claude-haiku-5.5 (already the top tier) | Oct 2026 | 0.10 / 0.50 |

Public evidence on them is thin. Qwen4-35B-A3B is reported at 25 on the Artificial Analysis
Intelligence Index and is noted as very verbose
([VentureBeat](https://venturebeat.com/technology/qwen4-35b-a3b-stuns-a-small-fast-cheap-apache-2-0-open-weights-model-that-can-run-locally-on-standard-laptops)).
For the rest no comparable score was found
([Artificial Analysis models](https://artificialanalysis.ai/models)). Verbose models cost more
than their price suggests, because every question pays for the output tokens.

## 3. Paid next steps (not run)

Each step needs approval. Costs are estimated from the stored token counts; the output-token
range covers models that write up to three times as much as gpt-oss-120b.

| Step | What it measures | Estimated cost |
| --- | --- | --- |
| 1. Same models on DeepInfra, test2, five routes without web | **Done 6 December ($0.0465):** same accuracy within noise, 82% to 86% cheaper, 3 to 7 times slower (section 2) | – |
| 2. The seven models above, with and without documents, 200 practice and 150 held-out questions | Which model should be the small or large tier | $0.80 to $1.85 |
| 3. Claude Haiku 5.5 judge on the answers the fair scorer marks wrong, checked against `labels.json` | Meaning-based accuracy, reproducibly | $0.15 to $0.35 |
| 4. Repair test2's web answers (about 320 Tavily searches) | Fair held-out numbers for web routes | free within the monthly quota, else about $2.60 |

After these, rerun the routing study with the winning models and the judged scores, fix the
rule in writing, and test it once on the held-out questions.
