# Chaos test

Run on 2026-12-04 with `neuroroute-eval chaos --tier large`: the `large` tier (openai/gpt-oss-120b) is blocked in the gateway, as if its provider were down, and 5 questions are sent to the `large` route. Each must be answered by the fallback tier `top` (anthropic/claude-haiku-5.5) and the trace must record it.

**5/5 answered through the fallback.**

| Question | Fallback in trace | Correct | Cost |
| --- | --- | --- | --- |
| fact-09482 | yes | yes | $0.000034 |
| fact-03070 | yes | yes | $0.000283 |
| fact-00869 | yes | yes | $0.000021 |
| fact-16559 | yes | yes | $0.000021 |
| fact-11763 | yes | yes | $0.000089 |

Model calls: 0 live, 5 replayed from data/replay.sqlite. The first run calls the fallback model live; reruns replay those answers, so they check the same fallback path for free.
