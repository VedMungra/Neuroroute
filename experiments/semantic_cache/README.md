# Semantic cache threshold (8 December 2026)

A reworded repeat of a question already answered should reuse that answer; a question that
only looks similar must never get it. `threshold.py` embeds 24 hand-written paraphrase pairs
(same answer) and 26 near-miss pairs (different answer) with the router's own model
(bge-small, local, free) and applies the guards (same numbers in the same order, same
negation). No model calls.

| | Result |
| --- | --- |
| Near misses stopped by the guards | 5 of 26 (different numbers or a negation) |
| Highest similarity of a near miss that passed the guards | **0.916** ("boiling point of water in Celsius" vs "... in Fahrenheit") |
| Lowest threshold with no near miss served | 0.921: 21 of 24 paraphrases served |
| **Chosen threshold** | **0.94**: 18 of 24 paraphrases served, no near miss, a 0.024 margin |

Paraphrases below 0.94 (answered by a model instead, which costs a little but is never
wrong because of the cache): "Capital city of Australia?" (0.908), "Which natural material
is the hardest?" (0.904), "Who is the latest Formula 1 world champion?" (0.867), and three
at 0.92 to 0.93.

The index is per process and in memory; the answers stay in the Redis cache with its usual
lifetime (24 hours, web answers 1 hour), and a question whose answer has expired or was
marked wrong is dropped from the index.
