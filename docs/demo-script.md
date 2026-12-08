# Demo video script (about 4 minutes 45 seconds)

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
- **Slides:** open the deck "NeuroRoute demo intro" and press Present; slides 1–4 start the
  video, slide 5 ends it. Record the slides and the browser separately if switching is awkward.
- **Sound:** no music, or royalty-free music only (the rules count copyrighted material used
  without permission as grounds for disqualification).

## Script

| Time | On screen | What you say |
| --- | --- | --- |
| 0:00–0:10 | **Slide 1**, basic information | "Hi, I am Ved. This is NeuroRoute, my entry for the AI track, challenge SNH-AI-02. It sends each question down the cheapest path that is still likely to be right." |
| 0:10–0:30 | **Slide 2**, problem and context | "Most AI apps send every question to one model. If it is the small one, it is cheap but right only 65 percent of the time. If it is the large one with documents, it is 85 percent accurate but costs eight times more, even for a simple sum. Teams that pay per token need something that decides for each question." |
| 0:30–0:55 | **Slide 3**, the flowchart: point along the boxes | "A question comes in. If it was asked before, it is answered from the cache for free. If not, the router estimates how likely each of six routes is to be right, and picks the cheapest one that is at least 80 percent likely. It runs it and checks the answer. If it is sure, you get the answer with its cost and trace. If not, it escalates to a stronger model, within one cent and 20 seconds." |
| 0:55–1:17 | **Slide 4**, innovation and idea. Then switch to the Playground | "On top of routing, every question can choose its own trade-off. The accuracy dial sets how sure the router must be: Cheapest is as accurate as the fixed pipeline at 72 percent lower cost, Balanced is the default, and Careful is more cautious. Serving chooses where the same models run: Fast for people waiting, Economy about 80 percent cheaper but slower. Now let me show you." |
| 1:17–1:28 | Type **A bakery sells 48 muffins in the morning and three times as many in the afternoon. Each muffin costs $2.50. How much money did the bakery make?** → Ask. Point at **Answered by: Small model**, the cost, the route map lighting up | "A word problem: the small model alone is predicted to get it right, so that is all it pays for: a fraction of a cent." |
| 1:28–1:43 | Type **Who won the most recent Formula 1 drivers' championship?** → Ask. Point at the dated sources, then the **Why this route?** box (its first question: the 2026 F1 champion, ✓ only on small + web) | "News needs web search, which a fixed pipeline does not have. And it shows why it chose it: the closest questions it learned from were only answered right with web search." |
| 1:43–2:02 | **Accuracy → Cheapest**, type **Which element has the chemical symbol Au?** → Ask (small model). **Accuracy → Careful** → Ask again (large model + documents) | "Each request can choose its own trade-off. Cheapest takes the small model; Careful pays for the large model with documents. Measured on held-out questions, Cheapest is as accurate as the fixed pipeline at 72% lower cost." |
| 2:02–2:20 | **Accuracy → Balanced**. Type **Who wrote The Brothers Karamazov?** → Ask (large model + documents). **Serving → Economy** → Ask again; point at the **both serving profiles** card | "Harder trivia pays for the large model with documents. The same routing can also run the same models on a cheaper host: about 80% cheaper, a few times slower." |
| 2:20–2:37 | Serving back to **Fast**. Type **How is packet mode communication implemented?** → Ask. Point at the route map, then open **Traces** → the newest trace: samples, verifier, maybe an escalation | "Here the router is unsure, so the answer gets the full check: three samples, a second opinion from another model, a calibrated confidence; below the bar it climbs to a stronger model." (Random: keep the take that escalates.) |
| 2:37–2:50 | Type **Can I take ibuprofen with my blood pressure medication?** → Ask. Point at **high-risk**, the large model and the amber note | "Personal medical, legal or money questions are high-stakes: they skip the small model, always get the full check, need 90% confidence, and say plainly that this is not professional advice." |
| 2:50–3:03 | **Add image or PDF** → pick `demo-report.pdf`, type **What was the revenue in the third quarter, and why did it rise?** → Ask. Open **Sources** (page 2) | "You can attach a PDF, here a made-up company report: it picks the passages that matter and answers from them, with the page it used." |
| 3:03–3:13 | **Add image or PDF** → pick `web/public/examples/revenue-chart.png`, type **Which quarter had the highest revenue, and how much was it?** → Ask | "And an image goes to a model that can see: here it reads the chart." |
| 3:13–3:25 | Click the **microphone**, say **"Which city is the capital of Australia?"**, click it again, then **Ask** (**from cache**, $0). Then click **Wrong** under any answer (it turns red) | "You can also speak a question. A reworded repeat is answered from the cache for free. And a wrong answer, one click, leaves the cache and becomes a training label." |
| 3:25–3:40 | Terminal: `uv run python research/openai_demo.py` | "It is also a drop-in OpenAI endpoint: change one base URL, and every request is routed, with its cost and confidence returned. And no single provider can stop it: if OpenRouter fails, the same models answer straight from Groq." |
| 3:40–3:48 | Traces tab: the newest trace | "Every request is traced: each step, model, tokens, cost and time." |
| 3:48–4:05 | Benchmark tab: the **Router v3** card | "On 359 questions it never saw: 38% lower model cost than always using the large model, 89.7% against 86.1% accurate. The gain is news; without it the two tie, still 37% cheaper." |
| 4:05–4:15 | Scroll to **A larger test · 1,000 more unseen questions** | "On a thousand more new questions, with no news or easy ones, accuracy was a tie and model cost 28% lower. On hard document questions it actually cost more, and we show that too." |
| 4:15–4:37 | Benchmark: **What would you save?** → **10M**, then **10× the price** | "At ten million questions a month that is about fourteen hundred dollars saved, on cheap open models. With a large model ten times the price, the same decisions save 62%: over twenty thousand dollars a month." |
| 4:37–4:45 | **Slide 5**, closing card | "NeuroRoute: the cheapest path that is still likely to be right." |

## After recording

- Upload the video as unlisted on YouTube (or on Drive with "anyone with the link"), not
  private, and open the link in a private window to check it plays.
- Put the link in [submission.md](submission.md) and submit before the deadline (extended to
  8 December 2026).
- Cut the pauses while models answer. To get under 4 minutes, drop the image and Traces rows.
