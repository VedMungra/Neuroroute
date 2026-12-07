# Demo video script (4 minutes)

Recorded on the live site (or `http://localhost:8088`). Each new question is a real model
call; a full recording with a few retakes costs about $0.05. The economy answer takes a few
seconds (DeepInfra is slower than Groq); try that question once before recording. Repeated questions come from the
cache for free, so use a question you have **not** asked recently when you want to show a real
route.

## Before recording

- Use a browser window about 1280 × 800, zoom 110%, other tabs closed.
- Open the Playground, Traces and Benchmark pages in three tabs.
- Have the chaos clip ready: record it separately (section "Chaos test" below) and cut it in.
- Optional: record the audio question in a quiet room; silence is now refused on purpose.

## Script

| Time | On screen | What you say |
| --- | --- | --- |
| 0:00–0:15 | Title card: "NeuroRoute", and "38% cheaper than always using the large model, 359 unseen questions" | "Most AI apps send every question to their biggest model and pay for it, even when a small model would do." |
| 0:15–0:40 | Playground, the **How NeuroRoute answers** panel | "NeuroRoute estimates each question, takes the cheapest model-and-tool path likely to get it right, checks the answer, and calls a stronger model only when it has to, within a budget." |
| 0:40–1:00 | Click **Math** → Ask. Point at `complexity: easy`, **Answered by: Small model**, cost and time, the router chart | "An easy question: the router predicts the small model alone will get this word problem right, so that's all it uses, for a fraction of a cent. The chart shows its estimate for every route; it takes the cheapest one above the dashed line." |
| 1:00–1:20 | Click **Simple fact** → Ask (Serving: **Fast**, the default). Point at **Answered by: Small model** and the cost. Then type "Which band released the album Rumours?" → Ask, and point at the larger model | "An everyday fact also goes to the small model: the router learned from 150 easy questions that it gets them right, so it answers 71% cheaper. Harder trivia is different: there it pays for the large model, still cheaper than sending everything there." |
| 1:20–1:45 | Under **Serving**, click **Economy (DeepInfra)** → Ask the same question. Point at the **Same question, both serving profiles** card | "Budget is part of the path too. The same router, tools and checks can run on a cheaper host. Same answer, about 80% cheaper, a few times slower. We measured it on 150 held-out questions: equal accuracy, 82% lower cost. So fast is the default for people waiting, economy is for batch work." |
| 1:45–2:05 | Serving back to **Fast**. Click **Document** → Ask. Open **Sources** | "A question about our document collection: retrieval again, and here is the passage the answer came from." |
| 2:05–2:20 | Click **Current events** → Ask. Point at the dated sources and the cost | "News needs web search, which a fixed pipeline doesn't have. The cost includes the search fee; we count it." |
| 2:20–2:45 | Type "How is packet mode communication implemented?" → Ask. Point at `complexity: high-risk`, the samples and verifier in **Every step it took**, the planned path | "Here the router is unsure, so the answer gets the full check: three samples, a second opinion from another model, a calibrated confidence. Below the bar, it escalates to a stronger model." (The models sample with some randomness: record two takes and keep the one that escalates.) |
| 2:45–3:00 | Click **Image** → Ask | "Images need vision, so an attached image goes to a model that can read it: the highest quarter is Q3, $2.6 million." |
| 3:00–3:12 | Traces tab: click the newest trace | "Every request is traced: each step, its model, tokens, cost and time." |
| 3:12–3:35 | Benchmark tab: the four tiles, then **Without current events** and **Web search fees** | "On 359 questions it never saw: 38% lower model cost than always using the large model, and 89.7% against 86.1% accurate, p = 0.015. We show the caveats too: the accuracy gain is news, without it the two tie, and web search has a fee, so it is the last resort and capped at 30 a day." |
| 3:35–3:47 | Chaos clip | "If a provider goes down, a circuit breaker and a backup model keep answering, and the trace records the fallback." |
| 3:47–4:00 | Closing card: repo and live URL | "NeuroRoute: the cheapest path that is still likely to be right." |

## Chaos test clip

1. Add `CHAOS_BLOCK_TIERS=large` to `.env`, then `docker compose up -d api` (on Azure: the same
   in `~/neuroroute`, then `bash deploy/up.sh`).
2. Playground → mode **Large model** → "Who painted the Mona Lisa?" → Ask. Show the
   **provider fallback** chip and the fallback step in the timeline.
3. Remove the line and restart the API again.

## After recording

- Upload the video (unlisted is fine) and put the link in [submission.md](submission.md).
- Keep it under 4 minutes; cut pauses while the model answers if needed.
