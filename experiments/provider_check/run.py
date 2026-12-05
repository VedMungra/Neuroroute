"""Same models, another provider: gpt-oss-20b and gpt-oss-120b through OpenRouter's DeepInfra
endpoint (bf16, unquantized) instead of Groq, on the 150 held-out questions (test2), every route
except web search. Spends OpenRouter credit (about $0.05 for the full run).

    uv run --extra eval python experiments/provider_check/run.py [limit] [concurrency]

Writes experiments/provider_check/deepinfra_test2.jsonl in the oracle's row format. Resumable:
finished (question, route) cells are skipped, failed ones run again. No replay cache (its key
has no provider, so it would return the stored Groq answers) and no fallback to another model.
"""

from __future__ import annotations

import asyncio
import collections
import json
import sys
from pathlib import Path

import httpx

from neuroroute.eval import data as dataset
from neuroroute.eval import harness
from neuroroute.eval.cli import _eval_date
from neuroroute.settings import get_settings
from neuroroute.wiring import build

HERE = Path(__file__).parent
OUT = HERE / "deepinfra_test2.jsonl"
PIN = {"order": ["deepinfra/bf16"], "allow_fallbacks": False}
PRICES = {"small": (0.03, 0.14), "large": (0.037, 0.17)}  # OpenRouter, 5 December 2026

# Which provider OpenRouter actually used, per model: from each response's "provider" field.
served: collections.Counter = collections.Counter()
_post = httpx.AsyncClient.post


async def _recording_post(self, url, *args, **kwargs):
    r = await _post(self, url, *args, **kwargs)
    if "openrouter.ai" in str(url):
        model = (kwargs.get("json") or {}).get("model")
        try:
            served[(model, r.json().get("provider") or f"http {r.status_code}")] += 1
        except Exception:
            served[(model, f"http {r.status_code}")] += 1
    return r


httpx.AsyncClient.post = _recording_post


async def main(limit: int, concurrency: int) -> None:
    comp = await build(get_settings(), for_eval=True, replay=None, today=_eval_date(), fallback=False)
    for tier, (pin_, pout) in PRICES.items():
        m = comp.cfg.models.models[tier]
        m.extra["provider"] = PIN
        m.price_in, m.price_out = pin_, pout
    del comp.cfg.routing.routes["small_web"]  # no web search: it would spend Tavily searches
    harness.ORACLE = OUT
    items = dataset.load_queries("test2")
    if limit:
        items = items[:limit]
    print(f"{len(items)} questions x {len(comp.cfg.route_names)} routes {comp.cfg.route_names}")
    n = {"i": 0}

    def tick(_row):
        n["i"] += 1
        if n["i"] % 25 == 0:
            print(f"  {n['i']} cells", flush=True)

    rows = await harness.run_oracle(comp, items, concurrency, tick)
    errors = [r for r in rows if r.get("error")]
    cost = sum(r.get("cost_all_samples_usd") or r.get("cost_usd") or 0.0 for r in rows)
    print(f"{len(rows)} rows, {len(errors)} with errors, billed ${cost:.4f}")
    for r in errors[:5]:
        print("  error:", r["id"], r["route"], str(r["error"])[:160])
    print("served by:", json.dumps({f"{m} | {p}": c for (m, p), c in served.items()}))


if __name__ == "__main__":
    asyncio.run(
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    )
