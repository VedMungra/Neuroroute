# NeuroRoute: SNH'26 submission

Everything the submission form asks for, ready to paste. Fill in the two blanks marked
**[fill in]** before submitting.

| Field | Value |
| --- | --- |
| Registration ID | **[fill in]** |
| Track | AI (Track 1) |
| Challenge | SNH-AI-02: adaptive AI inference |
| Repository | https://github.com/VedMungra/Neuroroute |
| Live demo | https://54-66-76-20.sslip.io |
| Demo video | **[fill in]** |

## Project title

**NeuroRoute: the cheapest path that is still likely to be right**

## Problem statement

Most AI applications run every input through one fixed pipeline, usually their largest model.
Simple questions pay for compute they don't need, while hard ones may need more: retrieval, web
search, a tool, a second model to check the answer, or a stronger model. A fixed pipeline cannot
tell these cases apart, so it is either expensive for everything or unreliable on the hard
cases.

**Who it is for:** teams and developers who run an AI feature and pay per token, such as a
support chatbot, an internal assistant or a search box. Through the OpenAI-compatible endpoint,
an app that already calls OpenAI can use NeuroRoute by changing one base URL.

## Solution overview

NeuroRoute designs a computational path for each input:

1. **Estimate.** A learned router (per-route ExtraTrees with Platt calibration over a sentence
   embedding and 11 simple signals, trained on 1,150 practice questions) predicts how likely
   each of six routes is to answer correctly: the small model
   alone, with a calculator, with document retrieval or with web search, and the large model
   alone or with retrieval. Its estimate is labelled `easy`, `moderate` or `high-risk`. An
   attached image goes to a vision model, and a recording is transcribed first.
2. **Choose.** It takes the cheapest route whose predicted success is at least τ = 0.80 and
   plans the escalation ladder behind it. "Cheapest" is the route's measured cost with the web
   search fee included, so a search is the last resort. Greetings and thanks skip all this.
3. **Execute.** Tools run, then the model, through a gateway with retries, a circuit breaker per
   model and fallback to another model tier.
4. **Check.** When the router was confident, a free check catches non-answers. When it was
   unsure, the small model answers three times, a model from a different family (Claude Haiku)
   gives a second opinion in borderline cases, and an isotonic calibrator turns the signals
   into a probability.
5. **Escalate or stop.** Below 75% confidence the question moves up one rung (the large model,
   then Claude Haiku with retrieval and web search together), within $0.01 and 20 seconds per
   question. Otherwise it returns, with every step traced.

## Key features

- **A drop-in gateway:** an OpenAI-compatible `/v1/chat/completions` (streaming included) and
  `/v1/models`, so an app that calls OpenAI can route through NeuroRoute by changing its base
  URL. Tested with the official OpenAI SDK.
- Learned, cost-aware routing across 6 model-and-tool routes, trained on an oracle run in which
  every training question went through every route.
- Calibrated confidence (expected calibration error 0.044 on held-out data) and automatic
  escalation within a per-request budget with a hard latency cap.
- Text, audio (Whisper, with a guard against silence being "heard" as a question), image
  input (a vision route) and PDF input (the passages that bear on the question are found
  locally and answered from, with page numbers as sources).
- **High-stakes requests handled more carefully:** personal medical, legal, financial or
  security advice skips the small model, always gets the full check, needs 0.90 confidence
  instead of 0.75, and says it is general information, not professional advice.
- **Reworded repeats are free:** a semantic cache reuses an answer when two questions are at
  least 0.94 similar and share their numbers and negation, so "capital of Austria" never gets
  the answer for "capital of Australia".
- **A feedback loop:** Right/Wrong buttons under each answer. "Wrong" removes the answer from
  the cache and becomes a training label; the router is retrained and replaced only if it does
  no worse on held-out questions.
- **Ablations:** what each part contributes, measured by switching one off at a time.
- **"Why this route":** each answer shows the 3 closest of the router's 1,150 practice
  questions and which of the six routes got each right, so every decision can be checked
  against the evidence it learned from. Free: no model call.
- **An accuracy dial:** Cheapest, Balanced or Careful per request (also in the OpenAI
  endpoint), with each setting's accuracy and cost measured on 358 held-out questions:
  cheapest matches the fixed pipeline's accuracy (84.4% against 84.9%) at 72% lower model cost.
- **Savings at scale:** a calculator on the Benchmark page turns the measured costs into a
  monthly bill for any volume, and shows the saving growing to 62% with a large model 10× the
  price.
- **No single provider to lose:** if OpenRouter fails, the small and large models answer from
  Groq's own API before any other model is tried.
- Cost and latency on every step of every request: tokens, model cost, web search fees,
  milliseconds. A live Metrics page and a Benchmark page.
- Reliability: retries, a circuit breaker per model, fallback to another model tier (chaos test:
  5/5 answered with the large model blocked), in-memory fallback when Redis stops, response
  cache, per-visitor and shared rate limits and daily spending caps.
- A dashboard that explains each answer in plain English, works on a phone, and shows the router's
  estimate, the planned path and every step.
- An honest benchmark: a fresh held-out split, a design frozen before testing, significance
  tests, and the caveats stated next to the headline.

## Results

**Router now live (router v3, 7 December):** end to end on 359 held-out questions that no
router saw, against the fixed pipeline (always the large model with documents):

| Held-out set | Questions | NeuroRoute | Fixed pipeline | Lower model cost (95% CI) |
| --- | --- | --- | --- | --- |
| Easy everyday questions | 51 | 100% | 100% | 71% (62% to 79%) |
| Trivia, maths, documents | 150 | 86.7% | 89.3% | 31% (19% to 42%) |
| First benchmark's questions, with 18 current events | 158 | 89.2% | 78.5% | 36% (25% to 46%) |
| **All** | **359** | **89.7%** | **86.1%** | **38% (31% to 45%)** |

- **38% lower model cost and 3.6 points more accurate** (McNemar p = 0.015). The accuracy gain
  is current events (100% against 17%); without them it is a tie (89.1% against 89.7%,
  p = 0.75) at 37% lower cost.
- Easy questions now go to the small model: the earlier router had never seen one and sent 98%
  of them to the large model; v3 answers them 71% cheaper at the same accuracy.
- The price is a slower tail: 3.1% of answers escalate, so p95 is 3.4 s against 1.1 s.
- Web search is a last resort: ranked by cost with its fee, once per request, results cut to
  600 characters, and limited to 30 searches a day (6 per visitor). 8.4% of the held-out
  questions searched. Details: [experiments/router_v3](../experiments/router_v3/README.md),
  [experiments/web_policy](../experiments/web_policy/README.md).

**A larger test (8 December):** 1,000 more unseen questions, equal thirds trivia, maths and
documents: 83.6% against 84.7% for the fixed pipeline (a tie, McNemar p = 0.14) at **28% lower
model cost** (95% CI 23% to 33%). Document questions cost 24% more: the checks on unsure ones
add cost for little gain. Details: [experiments/thousand](../experiments/thousand/README.md).

**First benchmark (router v1, 2 December):** fresh test split of 158 questions (40 TriviaQA, 50
GSM8K, 50 SQuAD, 18 current events) that no part of the design saw; the design was frozen in a
commit before any model answered them.

| Strategy | Accuracy | Model cost per question | p95 latency |
| --- | --- | --- | --- |
| Fixed pipeline (large model + retrieval) | 75.3% | $0.000380 | 1.8 s |
| **NeuroRoute** | **84.8%** | **$0.000242** | 1.7 s |
| Oracle: cheapest correct route (upper bound) | 92.4% | $0.000094 | – |

- **9.5 points more accurate** (McNemar p = 0.006) and **36% lower model cost** (95% CI 16% to
  52%). p95 latency showed no clear change.
- Most of the accuracy gain is current events, which the fixed pipeline cannot answer without
  web search. Without them (140 questions) NeuroRoute is as accurate within noise (82.9%
  against 84.3%) and 38% cheaper.
- Costs count model tokens. Web search is free on Tavily's plan up to 1,000 searches a month;
  at the paid rate ($0.008 a search) NeuroRoute would cost more per question than the fixed
  pipeline. This is reported on the Benchmark page.
- **A better router, validated on new questions:** retrained on 1,000 practice questions
  instead of 310, the router scored 84.0% against 78.7% for the original on 150 new held-out
  questions (McNemar p = 0.021), at $0.000208 per question. On those trivia, maths and document
  questions the fixed pipeline scores 88.7% at $0.000367. It is the live router since 5
  December, replaced by v3 on 7 December.
- The full confidence check changed no answer on this split and added 46% to the cost; the
  router alone was the better trade. The frozen design is reported as it was.
- Vision is routed by rule (an image means the vision route) and is not part of the benchmark,
  which has no labelled images.

## Tech stack

- **Backend:** Python 3.12, FastAPI, Pydantic, httpx, tenacity, SQLAlchemy and Alembic
  (Postgres 16), redis-py (Redis 7), qdrant-client (Qdrant), fastembed (bge-small-en-v1.5),
  scikit-learn, structlog.
- **Models:** gpt-oss-20b and gpt-oss-120b (on Groq through OpenRouter; on DeepInfra for the
  economy profile), Claude Haiku 5.5 (OpenRouter: top rung, verifier, vision), Whisper
  large-v3-turbo (Groq). Tavily web search, with the Wikipedia API as a free fallback. pypdf for
  PDF text.
- **Evaluation:** Hugging Face datasets, statsmodels and SciPy (McNemar, bootstrap), matplotlib.
- **Frontend:** React 19, Vite, Tailwind CSS, Recharts.
- **Infrastructure:** Docker Compose, Caddy (automatic HTTPS, security headers), GitHub Actions
  (API, integration, dashboard, security and Docker jobs), one AWS EC2 server (Sydney).

## Architecture and request flow

```mermaid
flowchart LR
    I[Input: text, audio or image] --> C{Complexity estimator<br/>learned router}
    C -- image --> V[Vision route<br/>Claude Haiku]
    C -- text --> G[Graph: cheapest route with p ≥ τ<br/>+ escalation ladder]
    G --> E[Execution<br/>tools, then model, via gateway]
    E --> K{Confidence check}
    K -- confident --> OUT[Answer + trace]
    K -- unsure, budget left --> X[Escalate one rung] --> E
    K -- budget spent --> LOW[Best answer, low confidence] --> OUT
    V --> OUT
```

Full diagrams: [architecture.md](architecture.md). Design reasoning:
[design-decisions.md](design-decisions.md). Numbers: [results.md](results.md).

## 30-second pitch

"Most AI apps send every question to their biggest model. NeuroRoute estimates how hard each
question is, takes the cheapest model-and-tool path likely to get it right, checks the answer,
and calls a stronger model only when it has to, within a budget. On 359 questions it had never
seen, it cost 38% less than always using the large model and was 3.6 points more accurate, with
p = 0.015. The gain comes from sending news questions to web search; without them it is just as
accurate and still 37% cheaper, and easy everyday questions cost 71% less. Every step, cost and
decision is traced and shown on the dashboard."

## Likely questions, short answers

| Question | Answer |
| --- | --- |
| Why a classifier and not an LLM as the router? | It decides in milliseconds, costs nothing, gives the same answer every time, and can be retrained when prices change. |
| How was τ = 0.80 chosen? | 5-fold cross-validation on 310 development questions: the cheapest τ whose accuracy stays within one point of the fixed pipeline. Frozen before the test. |
| Why this router? | Chosen by out-of-fold Brier score. On the first 310 practice questions kNN won (0.150, against 0.164 for XGBoost and 0.205 for logistic regression); on 1,000, ExtraTrees won (0.146), and on 150 new held-out questions it beat the original router 84.0% to 78.7% (p = 0.021). |
| Did the confidence checks help? | Not on the fresh test: they changed no answer and added 46% to the cost. On development data they did. We report that instead of hiding it; the next step is to check less, chosen by cross-validation. |
| Isn't the gain just web search? | Mostly, and we say so: without current events NeuroRoute is as accurate and 38% cheaper. Choosing web search only when needed is the point of routing. |
| What about web search fees? | Free up to 1,000 searches a month; at the paid rate NeuroRoute costs more per question. Shown on the Benchmark page and counted in live traces. |
| How do images, audio and PDFs work? | Audio is transcribed and then routed as text. An image goes to the vision route by rule, since the router was trained on text. A PDF's text is read on the server, the four most relevant passages go to the small model, and an unsure answer climbs to stronger models with the same passages. |
| What about medical or legal questions? | A rule spots personal medical, legal, financial and security advice: those skip the small model, get the full check and a higher bar, and say they are not professional advice. It caught 14 of 14 on a small hand-written set with no false alarms on 14 look-alikes; real-world recall will be lower. |
| How does feedback improve it? | A "Wrong" click removes the answer from the cache and stores a label. Retraining uses those labels and keeps the new router only if held-out accuracy is no lower and cost no more than 5% higher. |
| What if a provider goes down? | If a model fails, its circuit breaker opens and the next tier in its fallback chain answers; the chaos test answered 5 of 5 with the large model blocked. Small and large go through OpenRouter, and if OpenRouter fails the same model answers from Groq's own API before any other model is tried, so an OpenRouter outage does not stop text answers. |
| Isn't this just RouteLLM? | RouteLLM picks one of two models. NeuroRoute picks among six model-and-tool paths by their real cost (search fees included), learned from an oracle run where every practice question went through every path; it then checks the answer and escalates only when unsure, shows the closest practice questions behind each decision, and lets each request choose the trade-off. |
| The saving is a fraction of a cent. So what? | Per million questions: $222 against $360 of model cost. With a pricier large model, the same decisions save more (62% at 10× the price, router only), because 59% of questions never reach it. The Benchmark page has a calculator. |
| Why is "careful" barely better than "balanced"? | Measured, not assumed: past a bar of 0.80 more caution buys almost nothing on the held-out questions (88.5% to 88.8%) and costs more, which is why balanced is the default. |
| What if Redis goes down? | Answers continue from in-memory state on each server and switch back when Redis returns; tested by freezing the real Redis. |
| How do you stop runaway cost? | $0.01 and 20 seconds per question, a daily cap that serves only cached answers once reached, and a shared rate limit. |
| How fast is it? | About 0.6 s median; every call crosses the network, and cached answers return in milliseconds. p95 latency showed no clear change against the fixed pipeline. |
| Is this old code? | Written from 1 December; commit history and disclosures are in the repository. |

## Models, datasets and disclosures

See the README sections
[Models, datasets and licences](../README.md#models-datasets-and-licences) and
[Disclosures](../README.md#disclosures): model and dataset licences, third-party libraries,
related work, and AI assistance in writing the code.
