"""Eval harness: the oracle run (every query through every route) and strategy runs.
All model and web calls go through the replay cache, so reruns are free and repeatable."""

from __future__ import annotations

import asyncio
import hashlib
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from neuroroute.eval.data import DATA, QUERIES, read_jsonl, write_jsonl
from neuroroute.eval.scorers import score
from neuroroute.providers.replay import ReplayCache
from neuroroute.routes import plan_for_route
from neuroroute.tools.web import WebResult, WebSearch
from neuroroute.trace import Trace
from neuroroute.wiring import Components

ORACLE = DATA / "oracle.jsonl"


class CachedWebSearch(WebSearch):
    """Web results change daily; replaying them keeps current-events scores repeatable."""

    def __init__(self, inner: WebSearch, replay: ReplayCache):
        self.inner = inner
        self.replay = replay

    async def search(
        self,
        query: str,
        max_results: int = 4,
        recent_window: str | None = None,
        on_call: Callable[[], None] | None = None,
        paid: bool = True,
    ) -> list[WebResult]:
        raw = f"{max_results}|{query}" + (f"|{recent_window}" if recent_window else "")
        key = "web:" + hashlib.sha256(raw.encode()).hexdigest()
        hit = self.replay.get_json(key)
        if hit is not None:
            return [WebResult(**r) for r in hit]  # replayed: no billed search
        res = await self.inner.search(query, max_results, recent_window, on_call)
        self.replay.put_json(key, [r.__dict__ for r in res])
        return res


def estimated_latency_ms(steps: list[dict]) -> float:
    """End-to-end latency from recorded step latencies, so replayed runs report the latency
    the live calls had. Within a rung: tools run in sequence, samples in parallel, then the
    verifier. Rungs run in sequence."""
    by_rung: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for s in steps:
        by_rung[s.get("rung", 0)][s["kind"]].append(s.get("latency_ms", 0.0))
    total = 0.0
    for kinds in by_rung.values():
        total += sum(kinds.get("tool", [])) + sum(kinds.get("transcribe", []))
        total += max(kinds.get("route", []) + kinds.get("sample", []), default=0.0)
        total += sum(kinds.get("verify", []))
    return total


def _query_and_audio(item: dict) -> tuple[str | None, bytes | None, str]:
    if item.get("input") == "audio":
        p = Path(item["audio_path"])
        return None, p.read_bytes(), p.name
    return item["query"], None, "audio"


async def run_oracle(
    comp: Components, items: list[dict], concurrency: int = 4, progress=None
) -> list[dict]:
    """Every query through every route. For each route, the tier's self-consistency samples
    are taken too, so router labels and calibration data come from the same run."""
    cfg = comp.cfg
    ex = comp.engine.executor
    sem = asyncio.Semaphore(concurrency)
    # Only successful cells count as done; failed ones (rate limits, outages) run again.
    done = {(r["id"], r["route"]) for r in read_jsonl(ORACLE) if not r.get("error")}
    rows: list[dict] = []

    async def one(item: dict, route: str):
        if (item["id"], route) in done:
            return
        async with sem:
            plan = plan_for_route(cfg, route)
            n = cfg.routing.confidence.samples.get(plan.tier, 1)
            query, audio, fname = _query_and_audio(item)
            trace = Trace(query=query or "", mode=f"oracle:{route}")
            if audio is not None:
                text, _ = await comp.engine.audio.transcribe(audio, fname, cfg.models.audio)
                query = text
            try:
                att = await ex.run(plan, query, trace, rung=0, samples=n)
                first = att.samples[0]
                steps = [s.to_dict() for s in trace.steps]
                first_cost = sum(s["cost_usd"] for s in steps if s["kind"] in ("route", "tool"))
                row = {
                    "id": item["id"],
                    "route": route,
                    "category": item["category"],
                    "split": item["split"],
                    "answer": first,
                    "majority": att.answer,
                    "agreement": att.agreement,
                    "samples": att.samples,
                    "correct": score(item["category"], first, item["gold"])["correct"],
                    "correct_majority": score(item["category"], att.answer, item["gold"])[
                        "correct"
                    ],
                    "cost_usd": first_cost,
                    "cost_all_samples_usd": trace.cost_usd,
                    "latency_ms": max(
                        (s["latency_ms"] for s in steps if s["kind"] == "route"), default=0.0
                    )
                    + sum(s["latency_ms"] for s in steps if s["kind"] == "tool"),
                    "tokens_in": sum(s["tokens_in"] for s in steps if s["kind"] == "route"),
                    "tokens_out": sum(s["tokens_out"] for s in steps if s["kind"] == "route"),
                    "transcript": query if audio is not None else None,
                    # A failed search is an error too: the cell is re-run, not stored as if the
                    # route had its context (the web quota ran out mid-run once, unnoticed).
                    "error": att.error or att.tool_problem,
                }
            except Exception as e:
                row = {
                    "id": item["id"],
                    "route": route,
                    "category": item["category"],
                    "split": item["split"],
                    "error": str(e)[:300],
                    "correct": False,
                    "correct_majority": False,
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                }
            rows.append(row)
            if progress:
                progress(row)
            if len(rows) % 20 == 0:
                _append(rows[-20:])

    await asyncio.gather(*[one(it, r) for it in items for r in cfg.route_names])
    _append(rows[len(rows) - len(rows) % 20 :])
    return read_jsonl(ORACLE)


def rescore_oracle() -> tuple[int, int]:
    """Recompute correct / correct_majority from the saved answers (after a scorer change).
    Returns (rows whose label changed, rows scored)."""
    gold = {q["id"]: q for q in read_jsonl(QUERIES)}
    rows = read_jsonl(ORACLE)
    changed = 0
    for r in rows:
        if r.get("error") or r["id"] not in gold:
            continue
        q = gold[r["id"]]
        new = (
            score(q["category"], r["answer"], q["gold"])["correct"],
            score(q["category"], r["majority"], q["gold"])["correct"],
        )
        if new != (r["correct"], r["correct_majority"]):
            changed += 1
        r["correct"], r["correct_majority"] = new
    write_jsonl(ORACLE, rows)
    return changed, len(rows)


def _append(rows: list[dict]) -> None:
    if not rows:
        return
    # A retried cell replaces its earlier failed row, so each (query, route) appears once.
    new = {(r["id"], r["route"]) for r in rows}
    existing = [r for r in read_jsonl(ORACLE) if (r["id"], r["route"]) not in new]
    write_jsonl(ORACLE, existing + rows)


def oracle_table(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """{query_id: {route: row}} for rows without errors."""
    t: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        t[r["id"]][r["route"]] = r
    return t


async def run_strategy(
    comp: Components, items: list[dict], mode: str, concurrency: int = 4, progress=None
) -> list[dict]:
    sem = asyncio.Semaphore(concurrency)

    async def one(item: dict) -> dict:
        async with sem:
            query, audio, fname = _query_and_audio(item)
            try:
                res = await comp.engine.answer(query, mode, audio=audio, filename=fname)
            except Exception as e:
                return {
                    "id": item["id"],
                    "category": item["category"],
                    "correct": False,
                    "error": str(e)[:300],
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                    "used_large": True,
                    "escalations": 0,
                }
            s = score(item["category"], res.answer, item["gold"])
            row = {
                "id": item["id"],
                "category": item["category"],
                "input": item.get("input", "text"),
                "answer": res.answer,
                "correct": s["correct"],
                "route": res.route,
                "final_route": res.final_route,
                "confidence": res.confidence,
                "low_confidence": res.low_confidence,
                "escalations": res.escalations,
                "used_large": res.used_large,
                "fallback": res.fallback,
                "cost_usd": res.cost_usd,
                "latency_ms": estimated_latency_ms(res.steps),
            }
            if progress:
                progress(row)
            return row

    return await asyncio.gather(*[one(it) for it in items])


def oracle_strategy(
    items: list[dict], table: dict[str, dict[str, dict]], cost_order: list[str]
) -> list[dict]:
    """Upper bound: the cheapest route that answered correctly (or the cheapest route,
    counted wrong, when none did)."""
    out = []
    for it in items:
        routes = table.get(it["id"], {})
        correct = [r for r in cost_order if routes.get(r, {}).get("correct")]
        pick = correct[0] if correct else next((r for r in cost_order if r in routes), None)
        row = routes.get(pick, {}) if pick else {}
        out.append(
            {
                "id": it["id"],
                "category": it["category"],
                "correct": bool(correct),
                "route": pick,
                "final_route": pick,
                "cost_usd": row.get("cost_usd", 0.0),
                "latency_ms": row.get("latency_ms", 0.0),
                "escalations": 0,
                "used_large": pick in ("large", "large_rag"),
            }
        )
    return out
