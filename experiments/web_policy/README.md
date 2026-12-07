# Web search strategy (7 December 2026)

A web search costs $0.008 at Tavily's paid rate (the free plan covers 1,000 a month). A
small-model answer costs about $0.00005, so one search is worth about 160 small answers or 40
large ones. The router used to treat the web route as the fourth-cheapest route, every
escalation rung searched again, and the per-visitor dollar cap counted searches at the paid
rate. This study changed six things. Every number below was measured; the scripts are here.

## What changed

| # | Strategy | Why | Evidence |
| --- | --- | --- | --- |
| 1 | **Cost-aware route order.** Routes are ranked by measured model cost plus the search fee (`usd` per route in `config/routing.yaml`), so the web route comes last unless it is the only route likely to be right. | The web route was listed 4th of 6 although it costs 20 to 150 times more. | `simulate.py`: same accuracy, 25% to 70% fewer searches (table below). |
| 2 | **One search per request.** Escalation rungs reuse the results found at rung 0. | A web question that escalated twice paid for three identical searches. | `tests/test_web_strategy.py`, `tests/test_engine.py` |
| 3 | **Shorter results.** Each result is cut to 600 characters, at a word. | Results average about 1,000 characters; four of them were most of the prompt. | `trim.py`: accuracy unchanged, 30% fewer input tokens, web route 28% cheaper (below). |
| 4 | **Daily search limits by count:** 30 a day for everyone, 6 per visitor. Once used up, the web route is not chosen and the top rung answers without search. The dollar caps then count model calls only. | The free plan is a count (1,000 a month), not money; counting searches at $0.008 against a $0.05 visitor cap allowed six news questions a day per IP, shared by everyone behind one network. | `tests/test_web_strategy.py` |
| 5 | **No search for arithmetic.** A calculator route escalates to the top model with the calculator, not with documents and web search. | Rung 2 added retrieval and a search to every escalated sum. | `tests/test_web_strategy.py` |
| 6 | **No search for small talk.** "Thank you", "hi", "ok" get the smallest model once: no tools, checks or escalation. | "Thank you." reached the web route and escalated twice ($0.0017). | `tests/test_web_strategy.py` |
| 7 | **Free fallback:** when Tavily refuses or fails (out of quota), finds nothing, has no key, or today's search limit is used up, the search goes to Wikipedia's API at no fee; after a refusal Tavily is skipped for 10 minutes. | The web route kept its accuracy only while the quota lasted; a used-up limit now costs nothing instead of losing the search. Wikipedia asks for a contact in the User-Agent: set `WEB_SEARCH_CONTACT`. | `tests/test_web.py`, `tests/test_quick_wins.py` |
| 8 | **Web answers cached for an hour**, other answers for a day. | "Who won the latest..." should not be a day old. | `tests/test_quick_wins.py` |

Tried and not adopted:

- **A keyword "freshness" rule** that sends "latest", "today", "currently" and so on to web
  search. It fired on 60 maths word problems and old trivia ("went to the beach today") and
  missed most current-events questions, which name a year instead (`fresh_rule.py`: the
  strict version caught 2 of 48). The router, which reads the whole question, already sends
  current events to search; it is left to decide.
- **Choosing the cheaper of two near-equal routes** when no route reaches τ (`tie`). It saved
  little and cost 2 points on test2 (`simulate.py`); `tie` stays 0.

## Route order, measured on held-out questions (router v2, no model calls)

`simulate.py`, router-only accuracy at τ = 0.80 from stored answers. Searches per 100
questions; "total" adds the search fee at the paid rate.

| Held-out set | Policy | Accuracy | Model cost | Searches /100 | Total |
| --- | --- | --- | --- | --- | --- |
| fresh (158, 18 current events) | config order | 87.3% | $0.000233 | 17.7 | $0.001651 |
| | cost-aware | 87.3% | $0.000235 | 13.3 | $0.001298 |
| test2 (150, no current events) | config order | 84.0% | $0.000208 | 9.3 | $0.000955 |
| | cost-aware | 86.0% | $0.000218 | 2.7 | $0.000431 |

(test2 here still had the web answers made with an empty quota; see router v3 for the rerun.)

## Result length (`trim.py`, 88 questions on their saved searches)

48 current-events questions and the 40 trivia questions of the fresh split, small model, one
answer at temperature 0, the same search results each time.

| Kept per result | Current events | Trivia | Input tokens | Model cost |
| --- | --- | --- | --- | --- |
| whole result (about 1,000 characters) | 100% | 85.0% | 1,289 | $0.000225 |
| **600 characters** | **100%** | **87.5%** | **897** | **$0.000161** |
| 400 characters | 100% | 85.0% | 751 | $0.000138 |

600 keeps a margin over 400 at nearly the same saving.

## Cost of this study

About $0.03 of model calls (`trim.py`); `simulate.py` and `fresh_rule.py` make no calls.
