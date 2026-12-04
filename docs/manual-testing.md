# Manual testing guide

A hands-on walk through every feature, with what you should see at each step. Tick the boxes
as you go. Every new question is a real model call (usually under $0.001); asking the same
question again is served from the cache for free. The whole guide costs about $0.01 to $0.02.

## 0. Before you start

The stack runs in Docker (`docker compose ps` in `D:\neuroroute` should show api, web, redis,
qdrant and postgres as running).

Open the site in either place:

- **Browser pane:** `http://localhost:8088` (the production dashboard image on plain HTTP).
- **Your own Chrome or Edge:** `http://localhost:8088` as well. Use this one for audio (section
  7): the browser pane may not have a microphone.

If `localhost:8088` does not load, start the site container in PowerShell:

```powershell
docker run --rm -d --name neuroroute-site --network neuroroute_default -e DOMAIN=http://localhost:8088 -p 8088:8088 neuroroute-web
```

`https://localhost` also works in your own browser once you accept the local certificate
warning.

The complexity chip, planned path, answer check and search fees (sections 1 and 2) need the
API and dashboard images rebuilt after those changes, then the site container restarted:

```powershell
docker compose up -d --build api web
```

```powershell
docker rm -f neuroroute-site
```

```powershell
docker run --rm -d --name neuroroute-site --network neuroroute_default -e DOMAIN=http://localhost:8088 -p 8088:8088 neuroroute-web
```

## 1. Read an answer (Playground)

Before you ask, the right side shows **How NeuroRoute answers** in four steps. Ask **What is
the capital of Australia?** with the mode menu on **Auto: NeuroRoute chooses (recommended)**.

- [ ] **Answer:** Canberra, with a one-line summary under it: "Answered by the large model with
  document search. The router was confident, so one answer and a free check were enough."
- [ ] **Answered by / Cost / Time:** the route in plain words (its id underneath), the cost in
  $ and ₹, and the time.
- [ ] **Chips:** `complexity: moderate`. The router (v2, trained on 1,000 practice questions)
  sends trivia to the large model with documents: on its practice questions the small model
  alone got trivia right only 30–45% of the time. Hover a chip for what it means. The **Math**
  example is the one that shows `easy` and the `no large model` chip. Complexity is the router's estimate before anything runs:
  `easy` (small model alone), `moderate` (needs documents, web search or the large model),
  `high-risk` (no route reaches τ, so the full check runs).
- [ ] **Planned path:** `large_rag → top_rag_web`, with the route that answered
  highlighted. Later steps run only if the check fails.
- [ ] **Confidence bar:** about "Confidence 87%" and "above the 75% bar".
- [ ] **Technical details** (click to open): the raw reason, for example `cheapest route with
  p ≥ τ (0.80 ≥ 0.80); checks skipped (router p 0.80 ≥ 0.80), answer check passed`, the mode,
  the route ids and a link to the trace.
- [ ] **Router estimate** chart on the right: the chance each of the 6 routes gets it right,
  with the τ = 0.8 dashed line. The chosen route (blue) is the cheapest at or above the line.
- [ ] **Every step it took:** router decision → (retrieval or web search) → answer → check,
  each step with model, tokens, cost and time. The router step adds `complexity …` and
  `plan …`; the confidence step reads `sampling and verifier skipped (router p … ≥ 0.80) ·
  answer check passed`.
- [ ] Narrow the window (or open the site on a phone): the menu fits, the mode menu takes the
  full width, and the answer comes before the chart and the steps.

## 2. One question per route (auto mode)

| Ask | Expect |
| --- | --- |
| A bakery sells 48 muffins in the morning and three times as many in the afternoon. Each muffin costs $2.50. How much money did the bakery make? (the **Math** button) | **$480**, small model alone, `complexity: easy`, about 1 s |
| How did Genghis Khan observe the surrender terms after Samarkand fell? (the **Document** button) | Route **small_rag**, `complexity: moderate`; **Sources** shows the indexed passage; the answer says he reneged or executed the soldiers |
| How high is Victoria's Mount Bogong? | large_rag; **1,986 m** |
| Who won the most recent Formula 1 drivers' championship? (the **Current events** button) | Route **small_web**; **Kimi Antonelli**; Sources list dated news articles; cost about $0.0082, of which $0.008 is the web search fee (the timeline's web_search step shows `1 search`) |
| What was the Song dynasty's capital? | large_rag; **Hangzhou** |

- [ ] Each answer is right and the route matches the table.
- [ ] Web answers show source titles, links and dates; retrieval answers show passages.

Before the rebuild, the **Document** button asked a Tesla question that went to web search;
it now asks the Genghis Khan question, which is about an indexed passage.

## 3. Modes: fixed pipeline and forced routes

Use the mode menu next to **Ask**.

- [ ] **fixed pipeline** + "What is the capital of Australia?" → route `large_rag`, cost around
  $0.0003 to $0.0004: compare it with the auto answer in section 1. This is the baseline
  NeuroRoute is measured against.
- [ ] **force: small_math** + the muffin question → the timeline shows a **calculator** step with the
  model's expression and the evaluated value (480).
- [ ] **force: large** + any question → answered by `openai/gpt-oss-120b`, no `no large model` chip.
- [ ] Forced and fixed modes give one answer with no confidence check (the confidence bar is
  empty). Only `auto` checks and escalates.

## 4. Cache

- [ ] Ask **What is the capital of Australia?** again in auto mode → `cache hit` chip, cost $0,
  a few milliseconds.
- [ ] Ask **what is the capital of australia** (lower case, no question mark) → still a cache hit:
  the cache normalises the text.
- [ ] Change the mode to `fixed pipeline` and ask it again → not a cache hit; each mode is cached
  separately.

## 5. Confidence checks and escalation (auto mode)

The full checks (3 samples, the Claude Haiku verifier in the borderline band, escalation) run
only when no route reaches τ = 0.8; these answers show `complexity: high-risk`. These questions
escalated in the benchmark; the models sample with some randomness, so the exact steps can
differ between tries. An escalation that is still running at 20 s is stopped, and the
timeline shows a **budget** step `latency cap: 20000 ms reached during rung …`.

- [ ] **How is packet mode communication implemented?** → `complexity: high-risk`, starts on
  `large_rag`, which answers once (only the small model takes 3 samples); expect a **verifier**
  step and possibly an **escalate** step to `top_rag_web`, Claude Haiku with documents and web
  search (`answered by: Claude Haiku + documents + web` and `1 escalation` chips).
- [ ] **How many times was Boris Becker runner-up in the Men's Singles at Wimbledon?** → checks
  run on `small_web`; the expected answer is **4**.
- [ ] **If a train leaves at 14:35 and the trip takes 3 hours 50 minutes with a 25-minute delay,
  and the clocks go back one hour during the journey, what time does it arrive by the local
  clock?** (the **Hard** button) → the correct answer is **17:50**. Watch whether it is checked
  or escalated.
- [ ] Where checks ran, the timeline's confidence step shows `calibrated … · raw … · agreement …
  · verifier …`, and the confidence bar matches the calibrated value.

## 6. Input handling

- [ ] Empty box or spaces only → **Ask** stays disabled.
- [ ] **Ctrl+Enter** in the box sends the question.
- [ ] Paste more than 4,000 characters → a red error box saying the query is too long; no
  answer, no cost.

## 7. Audio (in your own browser at http://localhost:8088)

- [ ] Click **Record**, allow the microphone, say "What is the capital of France?", click **Stop**.
- [ ] Expect `heard: "What is the capital of France?"` above the answer **Paris**, and a
  **transcribe** step (Whisper) at the top of the timeline.
- [ ] While recording, the button shows **Stop** and a running timer.
- [ ] Record a few seconds of silence → a red box "Couldn't get an answer: No question heard in
  the recording (it sounded like "Thank you.")…", and no model is asked. Whisper turns silence
  into "Thank you." or "."; these used to be answered, and one took 18 s and $0.0018.
- [ ] A recording that cannot be decoded gives a plain error ("the audio could not be
  transcribed"), never a raw provider message.

## 7b. Images (vision route)

Each image question is one Claude Haiku call, about $0.0001 to $0.0005 depending on the
image size.

- [ ] Click the violet **Image** example → a sample chart is attached (thumbnail, name, 20 KB,
  **Remove**) and the box asks "Which quarter had the highest revenue, and how much was it?".
  The mode menu and **Record** are greyed out, and the line under them says the vision route
  will be used.
- [ ] **Ask** → the answer is **Q3, $2.6 million**; above it, "The image you sent"; **Answered by:
  Claude Haiku (vision)**; the `complexity: vision` chip; **Planned path: vision**; and
  "Confidence: not scored… the free answer check passed". The timeline shows the router step
  ("an image is attached, so vision processing is required"), the vision answer with its
  tokens and cost, and the answer check.
- [ ] Ask the same image and question again → `cache hit`, $0. Change the question → a new
  answer.
- [ ] **Add image** with your own PNG or JPEG, or paste a screenshot into the box (Ctrl+V), or
  drag a file onto the card. With no question typed, **Ask** still works and the image is
  described.
- [ ] Choose a PDF or a text file → "That file is not a supported image" and nothing is sent.
  An image over 5 MB is refused the same way.
- [ ] **Traces** shows the request with an `image` chip.

## 8. Traces, Metrics and Benchmark pages

- [ ] **Traces:** your questions are listed newest first, each with time, route in plain words,
  confidence, time taken and cost, plus chips (audio, cache hit, escalations, failed). Type in
  **Filter by question** to narrow the list. Click one → its answer, facts and every step on
  the right (on a phone it opens in place, with **← All traces** to go back). The URL changes
  to `#/traces/<id>`; reloading that URL opens the same trace.
- [ ] **Metrics:** the request count includes your questions; each number has a one-line
  explanation (cost saved against the fixed pipeline, typical and slow-case time, large model
  avoided, escalation rate, cache hit rate, average cost); the route chart uses plain names.
- [ ] **Benchmark:** four summary tiles at the top (+9.5 pts, 36%, 20%, 0.044), then
  "Held-out fresh test split · 158 queries"; the headline (9.5 points more
  accurate, 36% cheaper); the **Without current events** card (82.9% vs 84.3%, 38% cheaper);
  the **What the confidence checks added** card; the results table; the cost-vs-accuracy chart
  with the τ sweep; significance; route mix.

## 9. The API directly (optional)

Open `http://localhost:8000/docs` for the interactive API docs, or use PowerShell:

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/v1/config
Invoke-RestMethod http://localhost:8000/v1/answer -Method Post -ContentType application/json -Body '{"query": "What is the capital of Japan?"}'
```

- [ ] `/health` → `status: ok`, `router: extratrees` (v2), `calibrated: True`.
- [ ] `{"query": "   "}` → HTTP 422; `{"query": "hi", "mode": "nope"}` → HTTP 400.

## 10. Provider fallback (chaos test)

This blocks the large model as if its provider were down.

1. Open `D:\neuroroute\.env` in an editor, add the line `CHAOS_BLOCK_TIERS=large`, save.
2. In PowerShell, in `D:\neuroroute`: `docker compose up -d api` (restarts the API, about 30 s).
3. - [ ] **force: large** + "Who painted the Mona Lisa?" → answered anyway, with the
     `provider fallback` chip; the timeline shows a **fallback** step ("blocked (chaos test)")
     and the answer comes from `anthropic/claude-haiku-5.5`.
4. Remove the line from `.env`, save, and run `docker compose up -d api` again.

## 11. Daily spending cap

1. Add `DAILY_BUDGET_USD=0.0005` to `.env`, save, run `docker compose up -d api`.
2. - [ ] Ask two or three **new** questions → once about $0.0005 has been spent, the red box
     says "this demo's daily budget ($0.0005) is used up; it resets at 00:00 UTC".
   - [ ] Ask a question you asked before → still answered from the cache.
   - Web search fees count toward the cap, so a single web question ($0.008 fee) uses it up.
3. Remove the line, save, run `docker compose up -d api`.

## 12. Resilience: a service goes down

Run these in PowerShell in `D:\neuroroute`, one at a time, and bring each service back after.

- [ ] **Postgres down:** `docker compose stop postgres` → questions are still answered (traces
  are not saved); the Traces and Metrics pages show an error; `/health` reports
  `degraded`. Then `docker compose start postgres` → everything works again.
- [ ] **Qdrant down:** `docker compose stop qdrant` → **force: small_rag** + the Genghis Khan
  question is still answered, without sources; the retrieval step in the timeline shows the
  error. Then `docker compose start qdrant`.
- [ ] **Redis down:** `docker compose stop redis` → questions are still answered (the first
  one may take a second or two longer). The cache, rate limit, circuit breakers and daily cap
  switch to in-memory state on this server, so a question you asked before Redis stopped is
  answered again, and the repeat after that is a cache hit. `/health` reports `degraded` with
  `redis: false`. Then `docker compose start redis` → within a few seconds `/health` is `ok`
  again and Redis is used again.

## Found something?

Note the question, the mode, and the trace ID from the answer card, and what you expected.
The trace ID opens the exact steps on the Traces page.
