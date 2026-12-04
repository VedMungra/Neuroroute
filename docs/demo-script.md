# Demo video script (4 minutes)

Recorded on the live site (or `http://localhost:8088`). Each new question is a real model
call; a full recording with a few retakes costs about $0.05. Repeated questions come from the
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
| 0:00–0:15 | Title card: "NeuroRoute", and "$0.000380 → $0.000242 per question, +9.5 points" | "Most AI apps send every question to their biggest model and pay for it, even when a small model would do." |
| 0:15–0:40 | Playground, the **How NeuroRoute answers** panel | "NeuroRoute estimates each question, takes the cheapest model-and-tool path likely to get it right, checks the answer, and calls a stronger model only when it has to, within a budget." |
| 0:40–1:00 | Click **Math** → Ask. Point at `complexity: easy`, **Answered by: Small model**, cost and time, the router chart | "An easy question: the router predicts the small model alone will get this word problem right, so that's all it uses, for a fraction of a cent. The chart shows its estimate for every route; it takes the cheapest one above the dashed line." |
| 1:00–1:25 | Click **Simple fact** → Ask. Point at **Large model + documents** and `complexity: moderate` | "Trivia is different: from 1,000 practice questions the router learned that the small model alone gets trivia right less than half the time, so it pays for the large model with documents. That choice is what made the new router 5 points more accurate on questions it had never seen, and it is still cheaper than sending everything to the large model." |
| 1:25–1:50 | Click **Document** → Ask. Open **Sources** | "A question about our document collection: retrieval again, and here is the passage the answer came from." |
| 1:50–2:10 | Click **Current events** → Ask. Point at the dated sources and the cost | "News needs web search, which a fixed pipeline doesn't have. The cost includes the search fee; we count it." |
| 2:10–2:40 | Type "How is packet mode communication implemented?" → Ask. Point at `complexity: high-risk`, the samples and verifier in **Every step it took**, the planned path | "Here the router is unsure, so the answer gets the full check: three samples, a second opinion from another model, a calibrated confidence. Below the bar, it escalates to a stronger model." (The models sample with some randomness: record two takes and keep the one that escalates.) |
| 2:40–3:00 | Click **Image** → Ask | "Images need vision, so an attached image goes to a model that can read it: the highest quarter is Q3, $2.6 million." |
| 3:00–3:15 | Traces tab: click the newest trace | "Every request is traced: each step, its model, tokens, cost and time." |
| 3:15–3:40 | Benchmark tab: the four tiles, then **Without current events** and **Web search fees** | "On 158 held-out questions: 9.5 points more accurate than the fixed pipeline, significant at p = 0.006, at 36% lower model cost. We show the caveats too: most of the gain is news, and web search has a fee." |
| 3:40–3:52 | Chaos clip | "If a provider goes down, a circuit breaker and a backup model keep answering, and the trace records the fallback." |
| 3:52–4:00 | Closing card: repo and live URL | "NeuroRoute: the cheapest path that is still likely to be right." |

## Chaos test clip

1. Add `CHAOS_BLOCK_TIERS=large` to `.env`, then `docker compose up -d api` (on Azure: the same
   in `~/neuroroute`, then `bash deploy/up.sh`).
2. Playground → mode **Large model** → "Who painted the Mona Lisa?" → Ask. Show the
   **provider fallback** chip and the fallback step in the timeline.
3. Remove the line and restart the API again.

## After recording

- Upload the video (unlisted is fine) and put the link in [submission.md](submission.md).
- Keep it under 4 minutes; cut pauses while the model answers if needed.
