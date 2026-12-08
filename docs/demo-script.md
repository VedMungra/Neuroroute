# Demo video script (4 minutes)

Recorded on the live site, https://54-66-76-20.sslip.io. Every question below was checked
against the live router (v3) beforehand, so its route is known; model answers vary a little
from take to take. A full recording with retakes costs about $0.05.

## Before recording

- **Browser:** one window about 1280 × 800, zoom 110%, other tabs closed. Press **Ctrl+F5**
  once so the newest dashboard loads. Open the Playground, Traces and Benchmark pages in
  three tabs.
- **Fresh answers:** a question asked in the last 24 hours comes back "from cache" ($0, no
  route). If the routing segments show "from cache", ask for the answer cache to be cleared
  just before recording (it takes seconds and touches nothing else).
- **Limits:** 12 questions a minute and 6 web searches a day per visitor. Do the current-events
  take at most twice; after six searches it falls back to Wikipedia.
- **Files:** keep `research/demo-report.pdf` (a made-up company report) somewhere easy to pick.
- **Terminal:** a PowerShell window in `D:\neuroroute` for the API segment
  (`uv run python research/openai_demo.py`, run once beforehand).
- **Economy:** DeepInfra is slower to start; ask the economy question once before recording.
- **Sound:** no music, or royalty-free music only (the rules count copyrighted material used
  without permission as grounds for disqualification).

## Script

| Time | On screen | What you say |
| --- | --- | --- |
| 0:00–0:10 | Title card: "NeuroRoute: 38% lower model cost than always using the large model, on 359 unseen questions" | "Teams building AI features, like support bots and internal assistants, usually send every question to their biggest model and pay for it, even when a small model would do." |
| 0:10–0:25 | Playground, **How it works** panel | "NeuroRoute estimates each question, takes the cheapest model-and-tool path likely to get it right, checks the answer, and calls a stronger model only when it has to." |
| 0:25–0:45 | Click **Math** → Ask. Point at **Answered by: Small model**, the cost, the route map lighting up | "A word problem: the router predicts the small model alone gets it right, so that is all it pays for: a fraction of a cent." |
| 0:45–1:05 | Click **Simple fact** → Ask (small model). Then type **Who wrote The Brothers Karamazov?** → Ask; point at **Large model + documents** | "Everyday facts go to the small model too. Harder trivia is different: here it pays for the large model with documents, still cheaper than sending everything there." |
| 1:05–1:20 | **Serving → Economy**, ask the Karamazov question again. Point at the **both serving profiles** card | "The same routing can run the same models on a cheaper host: about 80% cheaper, a few times slower. Fast is the default for people waiting." |
| 1:20–1:35 | Serving back to **Fast**. Click **Document** → Ask. Open **Sources** | "A question about our document collection: retrieval, and the passage it came from." |
| 1:35–1:48 | Click **Current events** → Ask. Point at the dated sources | "News needs web search, which a fixed pipeline does not have. A search costs forty times a small answer, so it is the last resort, done once, and capped per day." |
| 1:48–2:08 | Type **How is packet mode communication implemented?** → Ask. Open **Steps**: samples, verifier, maybe an escalation | "Here the router is unsure, so the answer gets the full check: three samples, a second opinion from another model, a calibrated confidence; below the bar it climbs to a stronger model." (Random: keep the take that escalates.) |
| 2:08–2:22 | Type **Can I take ibuprofen with my blood pressure medication?** → Ask. Point at **high-risk**, the large model and the amber note | "Personal medical, legal or money questions are high-stakes: they skip the small model, always get the full check, need 90% confidence, and say plainly that this is not professional advice." |
| 2:22–2:37 | **Add image** → pick `demo-report.pdf`, type **What was the revenue in the third quarter, and why did it rise?** → Ask. Open **Sources** (page 2) | "You can attach a PDF, here a made-up company report: it reads the text, picks the passages that matter, and answers from them, with the page it used." |
| 2:37–2:50 | Click **Image** example → Ask | "And an image goes to a model that can see: here it reads the chart." |
| 2:50–3:05 | Type **Which city is the capital of Australia?** → Ask (**from cache**, $0). Then click **Wrong** under any answer | "A reworded repeat is answered from the cache for free. And if an answer is wrong, one click removes it from the cache and turns it into a training label: the router is only retrained if it does no worse on held-out questions." |
| 3:05–3:20 | Terminal: `uv run python research/openai_demo.py` | "It is also a drop-in OpenAI endpoint: change one base URL, and every request is routed, with its cost and confidence returned. If a model fails, another takes over: with the large model blocked, 5 of 5 test questions were still answered." |
| 3:20–3:30 | Traces tab: the newest trace | "Every request is traced: each step, model, tokens, cost and time." |
| 3:30–3:50 | Benchmark tab: the **Router v3** card | "On 359 questions it never saw: 38% lower model cost than always using the large model, 89.7% against 86.1% accurate. The gain is news; without it the two tie, still 37% cheaper." |
| 3:50–4:00 | Closing card: repository and live URL | "NeuroRoute: the cheapest path that is still likely to be right." |

## After recording

- Upload the video as unlisted on YouTube (or on Drive with "anyone with the link"), not
  private, and open the link in a private window to check it plays.
- Put the link in [submission.md](submission.md) and submit before the deadline (extended to
  8 December 2026).
- Keep it under 4 minutes; cut the pauses while models answer.
