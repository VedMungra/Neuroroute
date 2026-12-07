"""Does the web route need whole search results? Re-answers the stored web route questions
with each result cut to N characters (whole words), on the same saved search results (no new
searches), and compares accuracy and input tokens with the full text.

    uv run python experiments/web_policy/trim.py 600 400

Questions: every current-events question, and the fact questions of the fresh split (their
searches worked; the test2 ones ran with an empty quota). One answer each, small model,
temperature 0, as the oracle's first answer.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from neuroroute.eval import cli
from neuroroute.eval import data as dataset
from neuroroute.eval.scorers import score
from neuroroute.routes import plan_for_route
from neuroroute.trace import Trace


def main() -> None:
    limits = [None, *(int(a) for a in sys.argv[1:])]
    comp, replay = cli._components(fallback=False)
    items = [
        q
        for q in dataset.load_queries(None)
        if q["category"] == "current" or (q["category"] == "fact" and q["split"] == "fresh")
    ]
    plan = plan_for_route(comp.cfg, "small_web")
    ex = comp.engine.executor
    res: dict = defaultdict(lambda: defaultdict(list))
    for limit in limits:
        comp.cfg.routing.web.max_chars_per_result = limit

        async def one(q):
            t = Trace(query=q["query"], mode="trim")
            att = await ex.run(plan, q["query"], t, samples=1)
            route = [s for s in t.steps if s.kind == "route"]
            ok = score(q["category"], att.answer, q["gold"])["correct"]
            return q["category"], ok, sum(s.tokens_in for s in route), sum(s.cost_usd for s in route)

        async def all_():
            import asyncio

            sem = asyncio.Semaphore(4)

            async def guarded(q):
                async with sem:
                    return await one(q)

            return await asyncio.gather(*[guarded(q) for q in items])

        for cat, ok, tin, cost in cli._run(all_()):
            for key in (cat, "all"):
                res[limit][key].append((ok, tin, cost))
    print(f"{len(items)} questions; replay hits {replay.hits}, misses (paid) {replay.misses}")
    for limit in limits:
        name = "full text" if limit is None else f"{limit} chars"
        parts = []
        for key in ("current", "fact", "all"):
            v = res[limit][key]
            parts.append(
                f"{key} {np.mean([x[0] for x in v]):6.1%} (n={len(v)})"
            )
        v = res[limit]["all"]
        print(
            f"{name:10s} | " + " | ".join(parts)
            + f" | tokens in {np.mean([x[1] for x in v]):6.0f} | cost ${np.mean([x[2] for x in v]):.6f}"
        )


if __name__ == "__main__":
    main()
