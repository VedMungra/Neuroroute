"""What the 1,000-question run would save at other prices: the large model's price times k,
everything else as it was. The run is replayed from the saved model answers with every
provider and web search blocked, so it is free and cannot call out; it gives each step's tier
and cost, which rows.jsonl does not keep.

    uv run --extra eval python experiments/thousand/reprice.py   # writes docs/pricing.json

End to end (checks and escalation included), model tokens only. Accuracy was measured only
with today's models: another large model would answer differently.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from neuroroute import wiring
from neuroroute.eval import cli
from neuroroute.eval import data as dataset
from neuroroute.logs import configure_logging
from neuroroute.providers.base import ProviderError
from neuroroute.settings import get_settings

HERE = Path(__file__).parent
MULTIPLIERS = (1, 2, 5, 10, 20, 50)


class Blocked:
    """Stands in for every provider and for web search: a replay miss fails, never spends."""

    calls = 0

    async def complete(self, *args, **kwargs):
        Blocked.calls += 1
        raise ProviderError("blocked: replay only", provider="blocked", retryable=False)

    async def search(self, *args, **kwargs):
        Blocked.calls += 1
        raise RuntimeError("blocked: replay only")


async def main() -> None:
    configure_logging("ERROR")
    replay = cli.ReplayCache(cli.REPLAY)
    web = cli.CachedWebSearch(Blocked(), replay)
    comp = await wiring.build(
        get_settings(), for_eval=True, replay=replay, web=web, today=cli._eval_date()
    )
    comp.gateway.providers = {name: Blocked() for name in comp.gateway.providers}

    from qdrant_client import AsyncQdrantClient

    comp.retriever.client = AsyncQdrantClient(location=":memory:")
    await comp.retriever.ensure_collection()
    passages = dataset.read_jsonl(dataset.PASSAGES)
    passages += dataset.read_jsonl(HERE / "new_passages.jsonl")
    await comp.retriever.upsert(passages, batch=32)

    items = dataset.read_jsonl(HERE / "questions.jsonl")
    gate = asyncio.Semaphore(6)

    async def one(item: dict) -> tuple[float, float, float, bool, bool]:
        async with gate:
            auto = await comp.engine.answer(item["query"], "auto")
            fixed = await comp.engine.answer(item["query"], "fixed")
        large = sum(s["cost_usd"] for s in auto.steps if s["detail"].get("tier") == "large")
        searched = any(s["name"] == "web_search" for s in auto.steps)
        return large, auto.cost_usd - large, fixed.cost_usd, auto.used_large, searched

    got = await asyncio.gather(*[one(it) for it in items])
    if Blocked.calls:
        raise SystemExit(f"{Blocked.calls} calls were not in the replay cache: nothing written")
    n = len(got)
    large = sum(g[0] for g in got) / n
    other = sum(g[1] for g in got) / n
    fixed = sum(g[2] for g in got) / n
    curve = [
        {
            "large_price_x": k,
            "neuroroute_usd": k * large + other,
            "fixed_usd": k * fixed,
            "saving": 1 - (k * large + other) / (k * fixed),
        }
        for k in MULTIPLIERS
    ]
    report = {
        "n": n,
        "basis": "the live system end to end on the 1,000-question test; model tokens re-priced",
        "large_model": comp.cfg.models.models["large"].id,
        "large_share": sum(g[3] for g in got) / n,
        "web_share": sum(g[4] for g in got) / n,
        "curve": curve,
    }
    text = json.dumps(report, indent=2) + "\n"
    (HERE / "pricing.json").write_text(text)
    Path("docs/pricing.json").write_text(text)  # the Benchmark page's calculator
    print(f"{n} questions replayed, {replay.misses} misses; searched {report['web_share']:.1%}")
    for c in curve:
        print(
            f"large x{c['large_price_x']:>2}: ${c['neuroroute_usd'] * 1e6:7.0f} vs "
            f"${c['fixed_usd'] * 1e6:7.0f} per million  saving {c['saving']:.1%}"
        )


if __name__ == "__main__":
    asyncio.run(main())
