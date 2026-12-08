# Demo video script (4 minutes)

Recorded on the live site, https://54-66-76-20.sslip.io. Every question below was checked
against the live router (v3) beforehand, so its route is known; model answers vary a little
from take to take. A full recording with retakes costs about $0.05.

## Before recording

- **Browser:** one window about 1280 × 800, zoom 110%, other tabs closed. Press **Ctrl+F5**
  once so the newest dashboard loads. Open the Playground, Traces and Benchmark pages in
  three tabs. The example buttons are gone: paste each question from this script.
- **Fresh answers:** a question asked in the last 24 hours comes back "from cache" ($0, no
  route). After your practice run, open **Traces** and press **Clear my cache & reload** (it
  clears only your own questions); **Clear my traces** empties the Traces list too.
- **Prime the cache segment:** after clearing, ask **What is the capital of Australia?** once,
  so its reworded repeat in the script comes back from the cache.
- **Microphone:** allow microphone access once beforehand. In Chrome or Edge your words appear
  in the box as you speak; elsewhere they appear when you stop. Nothing is asked until **Ask**.
- **Limits:** 12 questions a minute and 6 web searches a day per visitor. Do the current-events
  take at most twice; after six searches it falls back to Wikipedia.
- **Files:** keep `research/demo-report.pdf` (a made-up company report) somewhere easy to pick.
- **Terminal:** a PowerShell window in `D:\neuroroute` for the API segment
  (`uv run python research/openai_demo.py`, run once beforehand).
- **Economy:** DeepInfra is slower to start; ask the economy question once before recording.
- **Accuracy dial:** start on **Balanced**. The Au question was checked offline against the
  live router: Cheapest → small model, Balanced → small + documents, Careful → large +
  documents. Don't ask it beforehand: a repeat comes from the cache and shows no route.
- **Why this route?** appears on answers routed after the new version is deployed; older
  cached answers don't have it.
- **Slides:** open the deck "NeuroRoute demo intro" and press Present; slides 1–3 start the
  video, slide 4 ends it. Record the slides and the browser separately if switching is awkward.
- **Sound:** no music, or royalty-free music only (the rules count copyrighted material used
  without permission as grounds for disqualification).

## Script

| Time | On screen | What you say |
| --- | --- | --- |
| 0:00–0:06 | **Slide 1**, title card | "NeuroRoute: a router that finds the cheapest path still likely to be right." |
| 0:06–0:18 | **Slide 2**, the problem | "Teams building AI features, like support bots and internal assistants, usually send every question to their biggest model. Easy questions overpay, news goes unanswered, and nobody checks the answer." |
| 0:18–0:32 | **Slide 3**, the solution. Then switch to the Playground | "NeuroRoute estimates each question, takes the cheapest model-and-tool path likely to get it right, checks the answer, and calls a stronger model only when it has to. It chooses among six paths, learned by trying every path on every practice question." |
| 0:32–0:43 | Type **A bakery sells 48 muffins in the morning and three times as many in the afternoon. Each muffin costs $2.50. How much money did the bakery make?** → Ask. Point at **Answered by: Small model**, the cost, the route map lighting up | "A word problem: the small model alone is predicted to get it right, so that is all it pays for: a fraction of a cent." |
| 0:43–0:58 | Type **Who won the most recent Formula 1 drivers' championship?** → Ask. Point at the dated sources, then the **Why this route?** box (its first question: the 2026 F1 champion, ✓ only on small + web) | "News needs web search, which a fixed pipeline does not have. And it shows why it chose it: the closest questions it learned from were only answered right with web search." |
| 0:58–1:17 | **Accuracy → Cheapest**, type **Which element has the chemical symbol Au?** → Ask (small model). **Accuracy → Careful** → Ask again (large model + documents) | "Each request can choose its own trade-off. Cheapest takes the small model; Careful pays for the large model with documents. Measured on held-out questions, Cheapest is as accurate as the fixed pipeline at 72% lower cost." |
| 1:17–1:35 | **Accuracy → Balanced**. Type **Who wrote The Brothers Karamazov?** → Ask (large model + documents). **Serving → Economy** → Ask again; point at the **both serving profiles** card | "Harder trivia pays for the large model with documents. The same routing can also run the same models on a cheaper host: about 80% cheaper, a few times slower." |
| 1:35–1:52 | Serving back to **Fast**. Type **How is packet mode communication implemented?** → Ask. Point at the route map, then open **Traces** → the newest trace: samples, verifier, maybe an escalation | "Here the router is unsure, so the answer gets the full check: three samples, a second opinion from another model, a calibrated confidence; below the bar it climbs to a stronger model." (Random: keep the take that escalates.) |
| 1:52–2:05 | Type **Can I take ibuprofen with my blood pressure medication?** → Ask. Point at **high-risk**, the large model and the amber note | "Personal medical, legal or money questions are high-stakes: they skip the small model, always get the full check, need 90% confidence, and say plainly that this is not professional advice." |
| 2:05–2:18 | **Add image or PDF** → pick `demo-report.pdf`, type **What was the revenue in the third quarter, and why did it rise?** → Ask. Open **Sources** (page 2) | "You can attach a PDF, here a made-up company report: it picks the passages that matter and answers from them, with the page it used." |
| 2:18–2:28 | **Add image or PDF** → pick `web/public/examples/revenue-chart.png`, type **Which quarter had the highest revenue, and how much was it?** → Ask | "And an image goes to a model that can see: here it reads the chart." |
| 2:28–2:40 | Click the **microphone**, say **"Which city is the capital of Australia?"**, click it again, then **Ask** (**from cache**, $0). Then click **Wrong** under any answer (it turns red) | "You can also speak a question. A reworded repeat is answered from the cache for free. And a wrong answer, one click, leaves the cache and becomes a training label." |
| 2:40–2:55 | Terminal: `uv run python research/openai_demo.py` | "It is also a drop-in OpenAI endpoint: change one base URL, and every request is routed, with its cost and confidence returned. And no single provider can stop it: if OpenRouter fails, the same models answer straight from Groq." |
| 2:55–3:03 | Traces tab: the newest trace | "Every request is traced: each step, model, tokens, cost and time." |
| 3:03–3:20 | Benchmark tab: the **Router v3** card | "On 359 questions it never saw: 38% lower model cost than always using the large model, 89.7% against 86.1% accurate. The gain is news; without it the two tie, still 37% cheaper." |
| 3:20–3:42 | Benchmark: **What would you save?** → **10M**, then **10× the price** | "At ten million questions a month that is about fourteen hundred dollars saved, on cheap open models. With a large model ten times the price, the same decisions save 62%: over twenty thousand dollars a month." |
| 3:42–3:52 | Scroll to **The accuracy dial** table | "Every number here, the dial included, is measured on questions it never saw." |
| 3:52–4:00 | **Slide 4**, closing card | "NeuroRoute: the cheapest path that is still likely to be right." |

## After recording

- Upload the video as unlisted on YouTube (or on Drive with "anyone with the link"), not
  private, and open the link in a private window to check it plays.
- Put the link in [submission.md](submission.md) and submit before the deadline (extended to
  8 December 2026).
- Keep it under 4 minutes; cut the pauses while models answer.
