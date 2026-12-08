# NeuroRoute

**Most LLM apps send every query to their biggest model. NeuroRoute sends each query down the
cheapest model-and-tool path that is still likely to be right, checks its own confidence, and
escalates only when it needs to, within a budget.**

Built solo for SNH'26 Track 1 (AI), challenge SNH-AI-02.

**Live demo:** <https://54-66-76-20.sslip.io> (no sign-in) · **API docs:**
<https://54-66-76-20.sslip.io/docs> · **OpenAI-compatible endpoint:**
`https://54-66-76-20.sslip.io/v1` · **Submission write-up:** [docs/submission.md](docs/submission.md)

It works like a hospital: triage (the router) sends you to the right department (a route), a
second opinion (the verifier) checks the answer, a referral (escalation) sends hard cases to a
specialist (a stronger model), and billing (the budget) stops over-treatment.

**Who it is for:** teams that run an AI feature and pay per token (a support chatbot, an
internal assistant, a search box). An app that already calls OpenAI changes one base URL.

## What is different

Routers such as RouteLLM pick one of two models. NeuroRoute:

- **Routes over model-and-tool paths, not just models:** six routes (small or large model,
  alone or with a calculator, document retrieval or web search), ranked by what each really
  costs, the web search fee included.
- **Learns from every option tried on every question:** each practice question was answered
  by every route (the oracle run), so the router learns which paths succeed, not which model
  "wins" a preference vote.
- **Checks its own answers and escalates only when unsure,** with a calibrated confidence and
  a per-request budget, and says why: each answer shows the closest practice questions it
  learned from and which routes got them right ("why this route").
- **Lets each request choose the trade-off:** an accuracy dial (cheapest, balanced, careful)
  whose cost and accuracy are measured, not guessed.
- **Reports honestly:** a held-out split frozen before testing, significance tests, ablations,
  and the cases where it does not win stated next to the headline.

## Results

### The router now live (router v3, 7 December)

End to end (router, answer checks, escalation) on **359 held-out questions** that no router
saw, against the fixed pipeline that always uses the large model with documents. Details and
scripts: [experiments/router_v3](experiments/router_v3/README.md).

| Held-out set | Questions | NeuroRoute | Fixed pipeline | Lower model cost (95% CI) |
| --- | --- | --- | --- | --- |
| Easy everyday questions | 51 | 100% | 100% | **71%** (62% to 79%) |
| Trivia, maths, documents (test2) | 150 | 86.7% | 89.3% | **31%** (19% to 42%) |
| First benchmark's questions, with 18 current events | 158 | 89.2% | 78.5% | **36%** (25% to 46%) |
| **All** | **359** | **89.7%** | **86.1%** | **38%** (31% to 45%) |

- **38% lower model cost** than always using the large model, and **3.6 points more accurate**
  (McNemar p = 0.015).
- **The accuracy gain is current events** (100% against 17%): the fixed pipeline cannot search
  the web. Without those 18 questions it is a tie, 89.1% against 89.7% (p = 0.75), still at 37%
  lower cost. By kind: facts 90% against 90%, maths 97% against 99%, documents 78% against 79%.
- **Easy questions go to the small model.** Router v2 had never seen a question like "What is
  the capital of France?" and sent 98% of them to the large model, costing 5% more than the
  fixed pipeline; v3 learned from 150 easy questions and answers them 71% cheaper at the same
  100%.
- **The price is a slower tail:** 3.1% of answers escalate, so the slowest 5% take 3.4 s against
  1.1 s (median 0.57 s against 0.51 s). The large model answered 42% of questions.
- **Web search is a last resort** ([experiments/web_policy](experiments/web_policy/README.md)):
  routes are ranked by measured cost with the $0.008 search fee included, a request searches at
  most once, results are cut to 600 characters (28% cheaper, same accuracy), and searches are
  limited by count (30 a day, 6 per visitor) to stay inside the free 1,000 a month; past the
  limit, or when Tavily fails, it searches Wikipedia for free. Web answers are cached for an
  hour, others for a day. 8.4% of the held-out questions searched. Costs above are model
  tokens; searches are counted apart.
- **When every model provider fails**, the last confident answer to the same question (kept a
  week) is returned, marked low confidence with its age, instead of an error.
- **Reworded repeats are free:** "whats the capital of france" reuses the cached answer to
  "What is the capital of France?" when the two are at least 0.94 similar and share their
  numbers and negation. On hand-written pairs that served 18 of 24 paraphrases and none of 26
  near misses such as "capital of Austria" for "capital of Australia"
  ([experiments/semantic_cache](experiments/semantic_cache/README.md)).
- **High-stakes requests are handled more carefully:** personal medical, legal, financial or
  security advice ("Can I take ibuprofen with my blood pressure medication?") skips the small
  model, always gets the full check and needs 0.90 confidence instead of 0.75, and the answer
  says it is general information, not professional advice (self-harm: where to find help).
  The rule caught 14 of 14 such requests and flagged none of 14 look-alikes on a small
  hand-written test set; real-world recall will be lower
  ([experiments/risk](experiments/risk/README.md)).
- **What each part is worth** (one switched off at a time, stored answers, free): without
  retrieval accuracy falls 12 points, without web search 4.4, without the small model 4.1 (and
  cost rises 34%); checks and escalation add 1.2 points for 17% more cost; NeuroRoute captures
  50% to 62% of a perfect router's saving ([experiments/ablations](experiments/ablations/README.md)).
- **PDF input:** attach a PDF and ask about it. Its text is read locally (pypdf: up to 10 MB, 50
  pages, 15 s), cut into passages, and the four that bear on the question (word overlap, then
  the router's embedding model, both free) go to the small model; an unsure answer climbs to
  the large model and Claude Haiku with the same passages. Sources show the page numbers. A
  scanned PDF without a text layer is refused with that reason.
- **Why this route:** every routed answer shows the 3 closest of the router's 1,150 practice
  questions and which of the 6 routes answered each correctly in the oracle run, so a
  decision can be checked against the evidence it came from. Free: one cached embedding and
  a dot product (`router/similar.py`, built by `scripts/build_similar.py`). The router itself
  is ExtraTrees, so this is an explanation by example, not its exact computation.
- **The accuracy dial:** each request can ask for `cheapest`, `balanced` (default) or
  `careful`, the confidence the router needs before taking a cheaper route. Router only, on
  358 held-out questions ([experiments/accuracy_dial](experiments/accuracy_dial/curve.py)):
  cheapest 84.4% right at 72% lower model cost than the fixed pipeline (84.9%); balanced
  88.5% at 48% lower; careful 88.8% at 37% lower. Past 0.80 more caution buys almost nothing,
  which is why balanced is the default.
- **What it saves at scale:** $222 against $360 of model cost per million questions at
  today's prices (end to end). The same routing decisions re-priced with a pricier large
  model save more, because the router keeps 59% of questions off it: 60% lower at 5× the
  price, 62% at 10× (router only, model tokens;
  [experiments/pricing](experiments/pricing/reprice.py)). Accuracy was measured only with
  today's models. The Benchmark page has a calculator for any monthly volume.

### A larger test: 1,000 more unseen questions (8 December)

Equal thirds of new TriviaQA, GSM8K and SQuAD questions that no split had used, through the
live system and the fixed pipeline ([experiments/thousand](experiments/thousand/README.md)):

| Questions | NeuroRoute | Fixed pipeline | Model cost |
| --- | --- | --- | --- |
| Trivia (333) | 82.6% | 82.6% | 17% lower |
| Maths (333) | 94.3% | 96.1% | 86% lower |
| Documents (334) | 74.0% | 75.4% | 24% higher |
| **All 1,000** | **83.6%** | **84.7%** | **28% lower** (95% CI 23% to 33%) |

Accuracy is a tie (McNemar p = 0.14), as on the earlier sets without news. There are no news or
easy everyday questions here, where NeuroRoute gains most. It costs more on document questions:
large + documents is the fixed pipeline's own call, and the extra checks on unsure questions
added cost for 2 more right answers.

### First benchmark (router v1, 2 December)

On a fresh test split of 158 questions that no part of the design saw (40 TriviaQA, 50 GSM8K,
50 SQuAD, 18 current events). The design was frozen in a commit before any model answered
them. Full table, significance tests and figures: [docs/results.md](docs/results.md).

| Strategy | Accuracy | Avg cost per query | p95 latency |
| --- | --- | --- | --- |
| Fixed pipeline (large model + RAG) | 75.3% | $0.000380 | 1.8 s |
| **NeuroRoute** | **84.8%** | **$0.000242** | 1.7 s |
| NeuroRoute, router only (ablation) | 84.8% | $0.000166 | 1.2 s |
| Oracle: cheapest correct route (upper bound) | 92.4% | $0.000094 | – |

- NeuroRoute was **9.5 points more accurate** than the fixed pipeline (McNemar p = 0.006) and
  **36% cheaper** (95% CI 16% to 52%). p95 latency showed no clear change.
- Most of the accuracy gain is current events (100% against 6%): the router sends them to web
  search, which the fixed pipeline does not have. Without them (140 questions) NeuroRoute is as
  accurate within noise (82.9% against 84.3%, p = 0.75) and 38% cheaper (95% CI 15% to 56%).
- Costs count model tokens only. Web search (Tavily) is free for 1,000 searches a month; above
  that it is $0.008 a search, and NeuroRoute searched on 32 of the 158 questions, which would
  bring it to about $0.0019 a question, more than the fixed pipeline (which never searches).
  Retrieval runs on our own index and has no fee. See
  [results.md, Web search fees](docs/results.md#web-search-fees).
- The confidence checks and escalation changed no answer on this split and added 46% to the
  cost: the router alone was as accurate at 56% below the fixed pipeline. See
  [design-decisions.md](docs/design-decisions.md), section 9.
- Calibration error (ECE) of the reported confidence: 0.044.
- **Router v2 (live since 5 December).** Retrained on 1,000 practice questions instead of 310,
  it scored **84.0% against 78.7%** for the benchmarked router on 150 new held-out questions
  (McNemar p = 0.021), at $0.000208 per question against $0.000154. On these trivia, maths and
  document questions the fixed pipeline scores 88.7% at $0.000367. Details:
  [practice-1000.md](docs/practice-1000.md) and design decisions section 12.
- **Scorer correction (5 December).** A bug was found after publication: typographic characters
  the models write (non-breaking hyphens, curly quotes, subscripts) made some correct answers
  fail. Rescoring the stored answers of every strategy the same way gives NeuroRoute 85.4% and
  the fixed pipeline 76.6% (+8.9 points, McNemar p = 0.013); without current events 83.6%
  against 85.7% (p = 0.55). The tables keep the original scoring.
- **Is the confidence formula the problem? (5 December)** 7,650 routing and escalation
  policies and learned weights, compared by nested cross-validation on stored answers: the best
  gains 1.5 points within the fixed pipeline's cost, and nothing beats v2 within its own. The
  limits are the models and the strict scorer (many right answers in other words count as
  wrong). The study also found that a failed web search was silent (fixed), and that the
  held-out web answers behind the router v2 numbers were made while the search quota was used
  up, which explains 5 of the 7 questions between v2 and the fixed pipeline. See
  [policy-study.md](docs/policy-study.md).
- **Scorers and models (5 December).** A fairer rule-based scorer (hyphens, number words,
  ranges, plurals, acronyms, answers inside a sentence) raises v2 from 84.4% to 87.4% on the
  practice set and the fixed pipeline from 88.7% to 92.0% on the held-out set. Every changed
  answer was read. By meaning, v2 is at about 91% (practice) and 89% to 90% (held-out). Run
  through DeepInfra instead of Groq (6 December, 150 held-out questions), the same two gpt-oss
  models kept their accuracy within noise and cut router v2's model cost by 82%, but were 3 to
  7 times slower. Groq stays the default ("fast"); an "economy" serving profile, chosen per
  request in the API and the Playground, runs the same routing on DeepInfra. See
  [scorer-and-models.md](docs/scorer-and-models.md).
- After the freeze, five ideas to raise accuracy were tested by cross-validation; the best gained
  about 5 points there but nothing on the held-out split, so the frozen router stays. See
  [design-decisions.md](docs/design-decisions.md), section 11.
- An earlier design lost on the first test split (79.0% against 82.3%); that run is kept in
  [docs/results_first_test.md](docs/results_first_test.md).

![Cost vs accuracy](docs/figures/cost_accuracy.png)

## How it works

```mermaid
flowchart LR
    Q[Query or audio] --> R[Router<br/>P success per route]
    R --> P{Any route<br/>with p ≥ τ?}
    P -- "yes: cheapest such route" --> ONE[One answer] --> FC{Free answer check:<br/>empty, refusal,<br/>missing number?}
    FC -- passed --> OUT
    FC -- failed --> E
    P -- "no: most likely route" --> A[Answer<br/>3 samples on small]
    A --> C{Calibrated<br/>confidence ≥ accept?}
    C -- yes --> OUT[Answer + trace]
    C -- no, budget left --> E[Escalate one rung<br/>large model → Haiku 5.5 + RAG + web]
    E --> C
    C -- no, budget or 20 s spent --> LOW[Best answer,<br/>low confidence] --> OUT
```

| Route | Components | Typical query |
| --- | --- | --- |
| `small` | openai/gpt-oss-20b (Groq) | Simple fact |
| `small_math` | 20B + AST-whitelist calculator | Arithmetic word problem |
| `small_rag` | 20B + Qdrant retrieval | Question about the indexed documents |
| `small_web` | 20B + Tavily search | Current events |
| `large` | openai/gpt-oss-120b (Groq) | Hard reasoning |
| `large_rag` | 120B + Qdrant retrieval | Hard document question; also the fixed baseline |
| `vision` | Claude Haiku 5.5 (OpenRouter), reads the image | A question about an attached image |

Escalation: rung 1 is the same tool on the large model; rung 2 is Claude Haiku 5.5 through OpenRouter (a different
provider) with retrieval and web context together. Audio is an input step: Whisper transcribes
it, then routing continues as text. An image goes to the `vision` route in one call, followed
by the free answer check; it has no fallback, because the other models cannot read images. Every model call goes through a gateway with retries, a
circuit breaker per model and a chain of fallbacks when one is down. Small and large are
called through OpenRouter; if OpenRouter fails, the same model answers from Groq's own API
(`small_direct`, `large_direct`), and only then Claude Haiku. Claude Haiku falls back to the
large model, then to the large model on Groq. So an OpenRouter outage no longer stops text
answers (tested in `tests/test_gateway.py`); images still need Claude Haiku.

More: [docs/architecture.md](docs/architecture.md) ·
[docs/design-decisions.md](docs/design-decisions.md) ·
[docs/submission.md](docs/submission.md) (submission write-up, pitch, judge Q&A) ·
[docs/demo-script.md](docs/demo-script.md) ·
[docs/manual-testing.md](docs/manual-testing.md)

## SNH-AI-02 compatibility

**Required architecture**

| Stage in the brief | NeuroRoute | Code | Visible in the dashboard |
| --- | --- | --- | --- |
| Input | Text, audio or an image; Whisper transcribes audio, and the router knows the question was spoken; an image's type is checked from its bytes (PNG, JPEG, WebP, GIF, up to 5 MB) | `api/app.py`, `tools/vision.py` | `transcribe` step, "Heard:" line, attached image |
| Complexity Estimator | Learned router (v3: per-route ExtraTrees, trained on 1,150 practice questions, 150 of them easy everyday ones): each route's chance of success from the query embedding and 11 simple signals, summed up as `easy`, `moderate` or `high-risk`. An attached image is `vision`: the router scores text only, so the input itself says vision processing is required | `router/`, `engine.py` | `complexity:` chip, router chart |
| Model/Tool Graph Generation | The cheapest route (model + tool, ranked by measured cost with the web search fee included) the router trusts, then its escalation ladder: a path through 6 routes × 3 rungs. NeuroRoute selects from this fixed graph rather than inventing new ones, which is what makes the choice learnable and testable. | `router/policy.py`, `escalation.py` | `planned path:` line |
| Execution | Tools (retrieval, web search, calculator), then model calls with retries, a circuit breaker per provider and provider fallback | `routes.py`, `providers/gateway.py` | Route timeline |
| Confidence Check | Every auto answer is checked: a free answer check on the fast path; self-consistency over 3 samples, a Claude Haiku verifier in the borderline band and an isotonic calibrator when the router is unsure | `checks.py`, `confidence.py` | Confidence bar, `confidence` step |
| Escalation/Termination | Stops at calibrated confidence ≥ 0.75; otherwise climbs at most 2 rungs within $0.01 and 20 s, then returns the best answer marked low confidence | `engine.py`, `budget.py` | `escalate` and `budget` steps, `low confidence` chip |

**The brief's example, measured** on the fresh test split (158 questions, median latency):

| Complexity | Brief | NeuroRoute | Cost per query | Accuracy |
| --- | --- | --- | --- | --- |
| Easy: small model alone | 120 ms | 0.57 s (58 questions) | $0.000048 | 55/58 |
| Moderate: retrieval, web search or the large model | 600 ms | 0.54 to 0.66 s (86) | $0.00015 to $0.00038 | 68/86 |
| High-risk: several models + verification | 2.5 s | 1.7 s (14) | $0.0011 | 11/14 |

Every model call crosses the network to Groq or OpenRouter, so even easy questions take about
half a second; cached answers return in milliseconds.

**Expected output**

| The brief asks for | Evidence |
| --- | --- |
| At least 3 components/models | gpt-oss-20b, gpt-oss-120b, Claude Haiku 5.5 (verifier, top rung and vision), Whisper; Qdrant retrieval, Tavily web search, a calculator |
| Dynamic routing | Learned router, τ chosen by cross-validation ([design-decisions.md](docs/design-decisions.md), sections 3 and 12) |
| Confidence estimation | Calibrated: expected calibration error 0.044 on the fresh split |
| Cost/latency tracking | Tokens, cost (model calls and web search fees) and milliseconds on every step of every trace; Metrics page |
| Automatic escalation | Up to 2 rungs; 4 test questions escalated |
| Measurable improvement over a fixed pipeline | Router v3 on 359 held-out questions: 38% lower model cost (95% CI 31% to 45%) and 89.7% against 86.1% accuracy (p = 0.015); a tie without current events. First benchmark (router v1): 9.5 points more accurate and 36% cheaper. See [Results](#results) |

**Vision and audio:** both are covered as inputs. The learned router and the benchmark cover text questions only: there is no labelled image set to learn or measure the vision route on, so an image is routed by rule, and its answers are not part of the results above.

## Run it

Needs Docker, [uv](https://docs.astral.sh/uv/) and Node 22+.

```bash
cp .env.example .env          # add GROQ_API_KEY, OPENROUTER_API_KEY, TAVILY_API_KEY
docker compose up -d --build  # API, Redis, Qdrant, Postgres, dashboard behind Caddy
```

- Dashboard: <https://localhost> (Caddy's local certificate) · API: <http://localhost:8000/docs>
- The frozen router and calibrator are in `models/` (hashes in `models/frozen.sha256`);
  without them the API falls back to a rule-based router.
- Public server: the live demo runs on one AWS EC2 Ubuntu server (2 vCPU, 8 GB). The guide in
  [deploy/azure.md](deploy/azure.md) was written for Azure; `deploy/setup.sh` and
  `deploy/up.sh` work on any Ubuntu VM (only Caddy exposed, and a daily spending cap set with
  `DAILY_BUDGET_USD`).
- Scaling out: the API keeps no state of its own. Rate limits, circuit breakers, spending caps
  and the answer cache live in Redis, traces in Postgres, documents in Qdrant, so more API
  replicas share them; each replica keeps its own semantic cache index (a miss costs one
  normal answer). If Redis stops, each replica carries on from memory and rejoins when it
  returns.

```bash
curl -s localhost:8000/v1/answer -H 'content-type: application/json' \
  -d '{"query": "What is the capital of Australia?"}'
```

Local development without Docker for the API:

```bash
uv sync --extra eval
docker compose up -d redis qdrant postgres
uv run alembic upgrade head
uv run uvicorn neuroroute.api.app:app --reload
cd web && npm install && npm run dev    # http://localhost:5173
```

### API

| Method | Path | What it does |
| --- | --- | --- |
| POST | `/v1/answer` | JSON `{query, mode, profile}`, or multipart with `audio` or `image` (PNG, JPEG, WebP or GIF up to 5 MB; images use `auto` mode). `mode`: `auto`, `fixed`, or a route name. `profile`: `fast` (default, Groq) or `economy` (the same models on DeepInfra: about 80% cheaper, 3 to 7 times slower) |
| POST | `/v1/chat/completions` | OpenAI-compatible, streaming or not (below) |
| GET | `/v1/models` | `neuroroute`, `neuroroute-fast`, `neuroroute-economy` |
| GET | `/v1/traces/{id}` | One request's step-by-step trace |
| GET | `/v1/traces` | Recent traces |
| GET | `/v1/metrics` | Cost saved, p50/p95 latency, escalation rate, route mix |
| GET | `/v1/benchmark` | Saved benchmark results |
| GET | `/v1/config` | Modes, τ, router and calibration status |
| GET | `/health` | Liveness and dependency checks |

### Use it from any OpenAI client

An app that already calls OpenAI can route through NeuroRoute by changing its base URL. The
router then picks the model and tools for each question.

```python
from openai import OpenAI

client = OpenAI(base_url="https://<host>/v1", api_key="unused")
reply = client.chat.completions.create(
    model="neuroroute",  # or neuroroute-economy: same routing, cheaper and slower provider
    messages=[{"role": "user", "content": "What is the capital of Australia?"}],
)
print(reply.choices[0].message.content)
print(reply.model_extra["neuroroute"])  # route, cost_usd, confidence, escalations, trace_id
```

- **Model names** pick the serving profile; any other name gets the default, so clients with a
  hard-coded model keep working.
- **One question per request:** the last user message is answered. Earlier turns are not used,
  and the response says so.
- **Images, recordings and PDFs:** an `image_url` part as a base64 data URL (remote URLs are
  refused: the server does not fetch addresses a caller names), an `input_audio` part, or a
  `file` part with a PDF as a data URL.
- **Ignored or refused:** NeuroRoute chooses models and tools itself, so sampling options are
  ignored, and `tools` or `n` > 1 get a 400.
- **Streaming** (`stream=True`) sends the checked answer as server-sent events, since the answer
  only exists after the confidence check.
- **Limits:** the same rate limits and daily caps as the dashboard. Errors use OpenAI's format,
  so the SDK raises its usual `BadRequestError` or `RateLimitError`.

Tested with the official OpenAI Python SDK in `tests/test_openai_compat.py`.

### Feedback: the self-optimizing loop

Each answer in the Playground has **Right** and **Wrong** buttons (`POST /v1/feedback`, only
for the visitor who asked).

1. **A wrong answer leaves the cache at once**, so the next ask is answered afresh.
2. **A verdict on a routed text answer is a router label:** "this question, on this route, was
   right or wrong". Answers from the cache, images, forced modes and escalated answers give no
   label, because the router did not choose what answered them.
3. **Retraining keeps a new router only if it is no worse.** `scripts/retrain_router.py` adds the
   labels to the practice questions (each route's model learns from the rows labelled for it),
   then compares the new router with the live one on the 359 held-out questions from stored
   answers, at no cost. It keeps the new one only if it is at least as accurate and at most 5%
   dearer; `--promote` writes it as the next router version.

```bash
curl -s -H "X-Admin-Token: $ADMIN_TOKEN" https://<host>/v1/feedback > feedback.json
uv run python scripts/retrain_router.py --feedback feedback.json [--promote]
```

The Metrics page counts right and wrong verdicts.

## Evaluation protocol

Development: 310 labelled questions. Every design choice (router type, τ, when to check,
calibration) is made on them by 5-fold cross-validation. Test: a fresh split of 158 questions,
built after the design was frozen and used once. The first build's own test split was used
once by an earlier design and then became development data (design decisions, section 8).

```bash
uv run neuroroute-eval build-dataset          # TriviaQA, GSM8K, SQuAD + data/current_events.jsonl + audio
uv run neuroroute-eval index                  # SQuAD passages -> Qdrant
uv run neuroroute-eval oracle --split dev     # every query x every route (resumable, replay-cached)
uv run neuroroute-eval summary                # accuracy, cost, latency per route x category
uv run neuroroute-eval cv                     # 5-fold CV: router type, τ, skip_above -> config/routing.yaml
uv run neuroroute-eval train --pool dev       # fit the chosen router on all development questions
uv run neuroroute-eval calibrate --pool dev   # isotonic calibration, out-of-fold router p
uv run neuroroute-eval build-fresh            # fresh test split + data/current_events_fresh.jsonl
uv run neuroroute-eval index                  # again, for the fresh split's passages
uv run neuroroute-eval oracle --split fresh
uv run neuroroute-eval benchmark --split fresh  # every strategy once + stats + figures
uv run neuroroute-eval report                 # rebuild docs/results.md from saved rows, no model calls
uv run neuroroute-eval chaos                  # block the large model, check the fallback
uv run locust -f locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 2m
```

Every model and web call is saved in `data/replay.sqlite`, so reruns are free and give the same
numbers. The date web prompts call "today" is pinned in `data/eval_date.txt` on the first run
(or set `ANSWER_DATE`). Latency in the benchmark is rebuilt from each call's recorded latency (samples in
parallel, rungs in sequence).

| Category | Source | Development + fresh test | Scoring |
| --- | --- | --- | --- |
| Simple facts | TriviaQA (rc.nocontext, validation) | 80 + 40 | Exact match on aliases; a short answer containing an alias also counts |
| Math word problems | GSM8K (main, test) | 100 + 50 | Numeric match on the final answer |
| Document questions | SQuAD v1.1 (validation), passages in Qdrant with 400 distractors | 100 + 50 | Normalised exact match, token F1 ≥ 0.67, or a gold span inside an answer of at most 10 words |
| Current events | Hand-written, dated gold answers with sources (`data/current_events.jsonl`, `data/current_events_fresh.jsonl`) | 30 + 18 | Key fact contained in the answer, then checked by hand |
| Audio | 20 of the questions above, read aloud | 20 | Same scorer as the original question |

Baselines: always-small, always-large-plus-RAG (the fixed pipeline), a kNN router, a
router-only ablation (no confidence check or escalation), and the oracle upper bound.

## Configuration

- `config/models.yaml`: model IDs, prices (USD per 1M tokens), timeouts, fallbacks. Confirm IDs
  and prices on Groq's models and deprecations pages and OpenRouter's models page before a run.
  A tier can also use `provider: anthropic` with an `ANTHROPIC_API_KEY` for direct access.
  The 20B and 120B models currently run on Groq but are called through OpenRouter, pinned to
  its Groq endpoint, because Groq's free tier (1,000 requests a day per model) is too small for
  the oracle. With a paid Groq account, the commented `provider: groq` entries switch them back.
  `GROQ_API_KEY` is still used for Whisper audio transcription.
- `config/routing.yaml`: routes, τ, confidence weights and band, escalation ladder.
- `config/budgets.yaml`: per-request caps, token bucket, circuit breaker.

## Tests

```bash
uv run ruff check . && uv run pytest -q --cov          # unit, property and contract tests
docker compose -f tests/integration/compose.yml up -d --wait
uv run pytest -q -m integration                        # real Redis, Postgres, Qdrant
cd web && npm test                                     # dashboard
SMOKE_URL=https://<host> uv run pytest -m smoke        # a live deployment, through Caddy
```

By hand: [docs/manual-testing.md](docs/manual-testing.md) walks through every feature with the
expected result at each step.

| Layer | What it checks |
| --- | --- |
| Unit | Router policy, confidence, escalation, budgets, cache, gateway retries and fallback, circuit breaker, scorers, calculator |
| Property-based (Hypothesis) | Thousands of generated inputs: the calculator only returns finite numbers or refuses (never runs code), the policy always picks the cheapest route at τ, budgets never overspend, the calibrator stays monotonic |
| API contract | Published routes and fields; blank, oversized or malformed input refused before any model call; 503 on provider outage; answers survive a trace-store outage |
| Integration | Real Redis (atomic token bucket under 50 concurrent requests, breaker shared across replicas, daily cap), Postgres (migrations up and down, concurrent trace writes), Qdrant (retrieval with the real embedding model), the whole app through its real wiring, Redis down at start-up, Redis frozen mid-run (answers keep coming from in-memory state) |
| Dashboard (Vitest) | API client errors, Playground answer and error states, Benchmark page rendered from the real `docs/results.json` |
| Smoke | A deployment end to end: health, frozen router, security headers, 16 MB body limit, internal ports closed |
| Security | Ruff's bandit rules, pip-audit, npm audit, gitleaks over the full history |
| Chaos and load | `neuroroute-eval chaos` blocks the large model: 5/5 questions answered by the fallback (Claude Haiku 5.5), all correct, fallback in every trace ([docs/chaos.md](docs/chaos.md)). Locust records p95 latency |

Model providers are faked in every automated test, so the suite is free and offline. Coverage of
the serving code is 88% from unit tests and 95% with integration tests; CI fails below 85%. CI
runs lint, all of the above except smoke, chaos and load, the dashboard build and the Docker
build on every push, with actions pinned to commit SHAs.

## Models, datasets and licences

| Item | Use | Licence or terms |
| --- | --- | --- |
| openai/gpt-oss-20b, openai/gpt-oss-120b via Groq | Small and large rungs (through OpenRouter's Groq endpoint), and Groq's own API as the backup when OpenRouter fails | Apache 2.0 weights; Groq and OpenRouter API terms |
| openai/gpt-oss-20b, openai/gpt-oss-120b via DeepInfra (bf16, through OpenRouter) | Economy serving profile | Apache 2.0 weights; OpenRouter and DeepInfra terms |
| anthropic/claude-haiku-5.5 via OpenRouter | Top rung, verifier, vision route, fallback | OpenRouter and Anthropic terms |
| Tavily Search API | Web search route | Tavily terms; free plan 1,000 searches a month |
| Wikipedia API (MediaWiki) | Free fallback search when the Tavily limit is reached or Tavily fails | Wikimedia API terms; article text CC BY-SA 4.0 |
| whisper-large-v3-turbo via Groq | Audio transcription | MIT weights; Groq API terms |
| BAAI/bge-small-en-v1.5 via fastembed | Embeddings for retrieval and router features | MIT |
| TriviaQA | Fact questions | Check the dataset card (listed as Apache 2.0) |
| GSM8K | Math questions | MIT |
| SQuAD v1.1 | Document questions | CC BY-SA 4.0 |

## Disclosures

- Third-party libraries: FastAPI, Uvicorn, Pydantic, structlog, the Groq and Anthropic SDKs, httpx (OpenRouter API),
  tenacity, qdrant-client, fastembed, scikit-learn, XGBoost, NumPy, pandas, joblib, redis-py,
  SQLAlchemy, asyncpg, Alembic, Typer, pypdf, Hugging Face datasets, statsmodels, SciPy,
  matplotlib, the OpenAI Python SDK (tests of the OpenAI-compatible API), React, Vite,
  Tailwind CSS, Recharts, Caddy. Versions are pinned in `uv.lock` and `web/package-lock.json`.
- Hosting: the live demo runs on one AWS EC2 server (Sydney), with HTTPS from Caddy and a
  sslip.io hostname.
- Related work, cited and not used as dependencies: RouteLLM, vLLM Semantic Router, aurelio
  semantic-router, cascadeflow, LLMRouter.
- AI assistance: parts of this codebase were written with an AI coding assistant (Claude Code).
