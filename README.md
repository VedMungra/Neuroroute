# NeuroRoute

**Most LLM apps send every query to their biggest model. NeuroRoute sends each query down the
cheapest model-and-tool path that is still likely to be right, checks its own confidence, and
escalates only when it needs to, within a budget.**

Built solo for SNH'26 Track 1 (AI), challenge SNH-AI-02.

It works like a hospital: triage (the router) sends you to the right department (a route), a
second opinion (the verifier) checks the answer, a referral (escalation) sends hard cases to a
specialist (a stronger model), and billing (the budget) stops over-treatment.

## Results

Filled by `neuroroute-eval benchmark` on the held-out test split. Full table, significance
tests and figures: [docs/results.md](docs/results.md).

> At accuracy statistically indistinguishable from the fixed pipeline, NeuroRoute cut cost by
> X% and p95 latency by Y%. *(placeholder until the benchmark runs)*

![Cost vs accuracy](docs/figures/cost_accuracy.png)

## How it works

```mermaid
flowchart LR
    Q[Query or audio] --> R[Router<br/>P success per route]
    R --> P[Cheapest route<br/>with p ≥ τ]
    P -- "router p ≥ 0.90" --> ONE[One answer,<br/>no checks] --> OUT
    P -- "router less sure" --> A[Answer<br/>3 samples]
    A --> C{Calibrated<br/>confidence ≥ accept?}
    C -- yes --> OUT[Answer + trace]
    C -- no, budget left --> E[Escalate one rung<br/>large model → Haiku 5.5 + RAG + web]
    E --> C
    C -- no, budget spent --> LOW[Best answer,<br/>low confidence] --> OUT
```

| Route | Components | Typical query |
| --- | --- | --- |
| `small` | openai/gpt-oss-20b (Groq) | Simple fact |
| `small_math` | 20B + AST-whitelist calculator | Arithmetic word problem |
| `small_rag` | 20B + Qdrant retrieval | Question about the indexed documents |
| `small_web` | 20B + Tavily search | Current events |
| `large` | openai/gpt-oss-120b (Groq) | Hard reasoning |
| `large_rag` | 120B + Qdrant retrieval | Hard document question; also the fixed baseline |

Escalation: rung 1 is the same tool on the large model; rung 2 is Claude Haiku 5.5 through OpenRouter (a different
provider) with retrieval and web context together. Audio is an input step: Whisper transcribes
it, then routing continues as text. Every model call goes through a gateway with retries, a
circuit breaker per provider and a Groq ⇄ OpenRouter fallback.

More: [docs/architecture.md](docs/architecture.md) ·
[docs/design-decisions.md](docs/design-decisions.md)

## Run it

Needs Docker, [uv](https://docs.astral.sh/uv/) and Node 22+.

```bash
cp .env.example .env          # add GROQ_API_KEY, OPENROUTER_API_KEY, TAVILY_API_KEY
docker compose up -d --build  # API, Redis, Qdrant, Postgres, dashboard behind Caddy
```

- Dashboard: <https://localhost> (Caddy's local certificate) · API: <http://localhost:8000/docs>
- Before a router is trained the API uses a rule-based router, so it works on day one.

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
| POST | `/v1/answer` | JSON `{query, mode}` or multipart with `audio`. `mode`: `auto`, `fixed`, or a route name |
| GET | `/v1/traces/{id}` | One request's step-by-step trace |
| GET | `/v1/traces` | Recent traces |
| GET | `/v1/metrics` | Cost saved, p50/p95 latency, escalation rate, route mix |
| GET | `/v1/benchmark` | Saved benchmark results |
| GET | `/v1/config` | Modes, τ, router and calibration status |
| GET | `/health` | Liveness and dependency checks |

## Evaluation protocol

About 330 labelled queries in five categories, split 60/20/20 per category. The test split is
used once.

```bash
uv run neuroroute-eval build-dataset   # TriviaQA, GSM8K, SQuAD + data/current_events.jsonl + audio
uv run neuroroute-eval index           # SQuAD passages -> Qdrant
uv run neuroroute-eval oracle          # every query x every route (resumable, replay-cached)
uv run neuroroute-eval summary         # accuracy, cost, latency per route x category
uv run neuroroute-eval train           # logistic regression vs XGBoost vs kNN, on validation
uv run neuroroute-eval calibrate       # isotonic calibration on validation
uv run neuroroute-eval tune            # choose τ on validation, write it to config/routing.yaml
uv run neuroroute-eval benchmark       # every strategy once on test + stats + figures
uv run neuroroute-eval chaos           # block the large model, check the fallback
uv run locust -f locustfile.py --host http://localhost:8000 --headless -u 20 -r 5 -t 2m
```

Every model and web call is saved in `data/replay.sqlite`, so reruns are free and give the same
numbers. The date web prompts call "today" is pinned in `data/eval_date.txt` on the first run
(or set `ANSWER_DATE`). Latency in the benchmark is rebuilt from each call's recorded latency (samples in
parallel, rungs in sequence).

| Category | Source | Count | Scoring |
| --- | --- | --- | --- |
| Simple facts | TriviaQA (rc.nocontext, validation) | 80 | Exact match on aliases; a short answer containing an alias also counts |
| Math word problems | GSM8K (main, test) | 100 | Numeric match on the final answer |
| Document questions | SQuAD v1.1 (validation), passages in Qdrant with 400 distractors | 100 | Normalised exact match, token F1 ≥ 0.67, or a gold span inside an answer of at most 10 words |
| Current events | Hand-written, dated gold answers (`data/current_events.jsonl`) | 30 | Key fact contained in the answer, then checked by hand |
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
uv run ruff check . && uv run pytest -q
```

Provider calls are mocked (respx for Groq and OpenRouter, a mock transport for Anthropic), so tests are free
and offline. CI runs lint, tests, the dashboard build and the Docker build on every push, with
actions pinned to commit SHAs.

## Models, datasets and licences

| Item | Use | Licence or terms |
| --- | --- | --- |
| openai/gpt-oss-20b, openai/gpt-oss-120b via Groq | Small and large rungs | Apache 2.0 weights; Groq API terms |
| anthropic/claude-haiku-5.5 via OpenRouter | Top rung, verifier, fallback | OpenRouter and Anthropic terms |
| whisper-large-v3-turbo via Groq | Audio transcription | MIT weights; Groq API terms |
| BAAI/bge-small-en-v1.5 via fastembed | Embeddings for retrieval and router features | MIT |
| TriviaQA | Fact questions | Check the dataset card (listed as Apache 2.0) |
| GSM8K | Math questions | MIT |
| SQuAD v1.1 | Document questions | CC BY-SA 4.0 |

## Disclosures

- Third-party libraries: FastAPI, Uvicorn, Pydantic, structlog, the Groq and Anthropic SDKs, httpx (OpenRouter API),
  tenacity, qdrant-client, fastembed, scikit-learn, XGBoost, NumPy, pandas, joblib, redis-py,
  SQLAlchemy, asyncpg, Alembic, Typer, Hugging Face datasets, statsmodels, SciPy, matplotlib,
  React, Vite, Tailwind CSS, Recharts, Caddy. Versions are pinned in `uv.lock` and
  `web/package-lock.json`.
- Related work, cited and not used as dependencies: RouteLLM, vLLM Semantic Router, aurelio
  semantic-router, cascadeflow, LLMRouter.
- AI assistance: parts of this codebase were written with an AI coding assistant (Claude Code).
