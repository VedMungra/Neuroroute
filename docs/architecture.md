# Architecture

NeuroRoute answers each query on the cheapest route the router trusts, checks its confidence
after the answer, and escalates one rung at a time only when needed, within a per-request
budget.

```mermaid
flowchart TD
    Q[Request: text, audio or image] --> A{Audio?}
    A -- yes --> W[Whisper transcribes] --> L
    A -- no --> L{Token bucket<br/>Redis}
    L -- over limit --> X[429]
    L -- ok --> C{Response cache}
    C -- hit --> OUT[Answer + trace]
    C -- miss --> R[Complexity estimator: learned router<br/>P success per route, embedding + signals]
    R --> P[Graph: cheapest route with p ≥ τ<br/>+ its escalation ladder]
    P -- "p ≥ skip_above (0.80)" --> ONE[One answer] --> FC{Free answer check<br/>empty, refusal, missing number}
    FC -- passed --> OUT
    FC -- failed --> B
    P -- "p < skip_above" --> E0[Rung 0: chosen route<br/>3 samples on the small model]
    E0 --> S[Confidence: agreement<br/>+ verifier in borderline band<br/>→ isotonic calibration]
    S -- "≥ accept" --> OUT
    S -- "< accept" --> B{Budget left?}
    B -- "no (cost or 20 s)" --> LOW[Best answer so far,<br/>flagged low confidence] --> OUT
    B -- yes --> E1[Rung 1: same tool, large model]
    E1 --> S
    B -- "yes, after rung 1" --> E2[Rung 2: Claude Haiku 5.5 via OpenRouter<br/>with retrieval + web]
    E2 --> S

    subgraph Every model call
      G[Gateway: retries with backoff → circuit breaker per model → fallback to another model]
    end
```

## Components

| Part | File | What it does |
| --- | --- | --- |
| Gateway | `src/neuroroute/providers/gateway.py` | Retries (tenacity), circuit breaker per served endpoint (only real outages count), fallback to another model tier, replay, a trace step per call. Resolves each tier through the request's serving profile: `fast` (default, Groq) or `economy` (the same models on DeepInfra) |
| Adapters | `providers/groq_provider.py`, `providers/openrouter_provider.py`, `providers/anthropic_provider.py` (optional) | Thin wrappers: Groq SDK, OpenRouter over httpx, Anthropic SDK; token and cost accounting |
| Routes | `src/neuroroute/routes.py` | Six plans: model tier + tools (none, math, rag, web); samples in parallel. Web prompts carry today's date; recent-events questions search the past year's news first |
| Router | `src/neuroroute/router/` | Per-route ExtraTrees with Platt calibration over bge-small embeddings + 11 signals, trained on 1,150 practice questions, 150 of them easy everyday ones (v3, live since 7 December; about 75 ms per question). Routes are ranked by measured cost, web search fee included. The first benchmark measured v1, kNN on 310; v3's held-out result is in experiments/router_v3. Its estimate gives the complexity label |
| Policy | `router/policy.py` | Cheapest route with predicted success ≥ τ, else the highest |
| Confidence | `src/neuroroute/confidence.py` | Self-consistency agreement, verifier only in the borderline band, isotonic calibration |
| Vision | `src/neuroroute/tools/vision.py` | An attached image (type checked from its bytes) goes to Claude Haiku 5.5 in one call; no fallback, cached by question plus image hash |
| Answer check | `src/neuroroute/checks.py` | Free check of fast-path answers: empty, refusal, or a how-many question without a number escalates |
| Ladder | `src/neuroroute/escalation.py` | Up to two rungs: large model with the same tool, then Haiku with retrieval + web |
| Budget | `src/neuroroute/budget.py` | Per-request caps ($0.01 of model calls; 20 s, which also cancels a running escalation); daily cap; Redis token bucket shared by all replicas |
| Engine | `src/neuroroute/engine.py` | One request start to finish; writes the trace |
| API | `src/neuroroute/api/app.py` | FastAPI; stateless; request ID in every log line |
| Eval | `src/neuroroute/eval/` | Dataset build, oracle run, training, calibration, τ tuning, benchmark, stats |

## Why it scales

The API holds no state. The token bucket, response cache and circuit-breaker state live in
Redis, so replicas can be added behind Caddy without coordination. Traces go to Postgres.
A model outage is absorbed by its breaker and the fallback to another model tier; the chaos
test (`neuroroute-eval chaos`, or `CHAOS_BLOCK_TIERS=large` on the API) shows it. Every tier is
currently reached through OpenRouter, so an outage of OpenRouter itself is not covered until a
second provider is configured.
