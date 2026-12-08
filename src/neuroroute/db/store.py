"""Trace storage and the dashboard's aggregate metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any, Protocol

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from neuroroute.config import DEFAULT_PROFILE
from neuroroute.db.models import Base, FeedbackRow, TraceRow


class Store(Protocol):
    async def save(self, row: TraceRow) -> None: ...


class NullStore:
    """For eval runs: nothing is written."""

    async def save(self, row: TraceRow) -> None:
        return None


def trace_to_dict(t: TraceRow, with_steps: bool = True) -> dict[str, Any]:
    d = {
        "id": t.id,
        "created_at": t.created_at.isoformat() if t.created_at else None,
        "query": t.query,
        "input_kind": t.input_kind,
        "mode": t.mode,
        "route": t.route,
        "final_route": t.final_route,
        "answer": t.answer,
        "confidence": t.confidence,
        "low_confidence": t.low_confidence,
        "reason": t.reason,
        "escalations": t.escalations,
        "cached": t.cached,
        "fallback": t.fallback,
        "used_large": t.used_large,
        "cost_usd": t.cost_usd,
        "baseline_cost_usd": t.baseline_cost_usd,
        "latency_ms": t.latency_ms,
        "status": t.status,
        "router_probs": t.router_probs,
        "sources": t.sources,
        "feedback": (
            {"correct": t.feedback.correct, "comment": t.feedback.comment} if t.feedback else None
        ),
    }
    if with_steps:
        d["steps"] = [
            {
                "idx": s.idx,
                "kind": s.kind,
                "name": s.name,
                "model": s.model,
                "provider": s.provider,
                "rung": s.rung,
                "tokens_in": s.tokens_in,
                "tokens_out": s.tokens_out,
                "cost_usd": s.cost_usd,
                "latency_ms": s.latency_ms,
                "detail": s.detail,
            }
            for s in t.steps
        ]
    return d


class TraceStore:
    def __init__(self, url: str, engine: AsyncEngine | None = None):
        self.engine = engine or create_async_engine(url, pool_pre_ping=True)
        self.session = async_sessionmaker(self.engine, expire_on_commit=False)

    async def init(self) -> None:
        """Create tables if missing. Alembic owns migrations in production; this keeps a
        fresh local or test database usable without them."""
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def healthy(self) -> bool:
        try:
            async with self.engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    async def save(self, row: TraceRow) -> None:
        async with self.session() as s, s.begin():
            s.add(row)

    async def save_feedback(self, trace_id: str, correct: bool, comment: str | None) -> None:
        """The asker's verdict on a trace; a new one replaces the old."""
        async with self.session() as s, s.begin():
            await s.merge(FeedbackRow(trace_id=trace_id, correct=correct, comment=comment))

    async def delete_session(self, session_id: str) -> int:
        """Delete one browser session's traces, with their steps and verdicts. Returns how
        many traces went."""
        q = select(TraceRow).where(TraceRow.session_id == session_id)
        async with self.session() as s, s.begin():
            rows = list((await s.execute(q)).scalars())
            for row in rows:
                await s.delete(row)  # steps and feedback go with it (cascade)
        return len(rows)

    async def labelled(self, limit: int = 5000) -> list[TraceRow]:
        """Traces with a verdict, newest first: the raw material for retraining the router."""
        q = (
            select(TraceRow)
            .join(FeedbackRow, FeedbackRow.trace_id == TraceRow.id)
            .order_by(FeedbackRow.created_at.desc())
            .limit(limit)
        )
        async with self.session() as s:
            return list((await s.execute(q)).scalars())

    async def get(self, trace_id: str) -> TraceRow | None:
        async with self.session() as s:
            return await s.get(TraceRow, trace_id)

    async def recent(self, limit: int = 50, session_id: str | None = None) -> list[TraceRow]:
        """Newest first; only one browser session's traces when session_id is given."""
        q = select(TraceRow).order_by(TraceRow.created_at.desc()).limit(limit)
        if session_id is not None:
            q = q.where(TraceRow.session_id == session_id)
        async with self.session() as s:
            res = await s.execute(q)
            return list(res.scalars())

    async def metrics(
        self, window: int = 1000, baseline_usd: dict[str, float] | None = None
    ) -> dict[str, Any]:
        """Aggregates over the last `window` requests. `baseline_usd`: what the fixed pipeline
        costs per question under each serving profile; without it, the per-row estimate saved
        with each trace is used."""
        recent = await self.recent(window)
        if not recent:
            return {"requests": 0}
        # Failed requests have no answer: they count as errors, not as savings.
        rows = [r for r in recent if r.status == "ok"]
        errors = len(recent) - len(rows)
        n = len(rows)
        # Fallbacks within the same window as everything else on the page.
        fallbacks = Counter(
            s.provider or "?" for r in recent for s in r.steps if s.kind == "fallback"
        )
        if n == 0:
            return {
                "requests": len(recent),
                "answered": 0,
                "errors": errors,
                "error_rate": 1.0,
                "fallbacks_by_provider": dict(fallbacks),
            }
        lat = np.array([r.latency_ms for r in rows])
        cost = sum(r.cost_usd for r in rows)
        fees = sum(_tool_fees(r) for r in rows)
        searches = sum(_searches(r) for r in rows)
        # Cost saved compares like with like, the way the benchmark does: the router's own
        # decisions (auto mode, not served from the cache) on text questions, by model cost
        # (no web search fees, no transcription, which the fixed pipeline would pay too),
        # against the fixed pipeline on the same serving profile. Image questions are left
        # out: the fixed pipeline is a text model and cannot answer them.
        compared = [
            r for r in rows if r.mode == "auto" and not r.cached and r.input_kind != "image"
        ]
        routed = sum(r.cost_usd - _tool_fees(r) - _transcription(r) for r in compared)
        base = sum(
            baseline_usd.get(trace_profile(r), r.baseline_cost_usd)
            if baseline_usd
            else r.baseline_cost_usd
            for r in compared
        )
        mix = Counter(r.final_route or "none" for r in rows)
        return {
            "requests": len(recent),
            "answered": n,
            "errors": errors,
            "error_rate": errors / len(recent),
            "cost_usd": round(cost, 6),
            "search_fees_usd": round(fees, 6),
            "searches": searches,
            "compared": len(compared),
            "model_cost_usd": round(routed, 6),
            "baseline_cost_usd": round(base, 6),
            "cost_saved_usd": round(base - routed, 6) if compared else None,
            "cost_saved_pct": round(100 * (base - routed) / base, 1) if base else None,
            "avg_cost_usd": cost / n,
            "p50_ms": float(np.percentile(lat, 50)),
            # An observed time, not one interpolated between the slowest answers: with few
            # requests this is the slowest one, and the page says so.
            "p95_ms": float(np.percentile(lat, 95, method="higher")),
            "max_ms": float(lat.max()),
            "escalation_rate": sum(r.escalations > 0 for r in rows) / n,
            "large_avoided_rate": sum(not r.used_large for r in rows) / n,
            "cache_hit_rate": sum(r.cached for r in rows) / n,
            "low_confidence_rate": sum(r.low_confidence for r in rows) / n,
            "route_mix": {k: v / n for k, v in mix.most_common()},
            "fallbacks_by_provider": dict(fallbacks),
            "feedback": {
                "right": sum(1 for r in recent if r.feedback and r.feedback.correct),
                "wrong": sum(1 for r in recent if r.feedback and not r.feedback.correct),
            },
            "window": len(recent),
        }


def _tool_fees(r: TraceRow) -> float:
    """Web search fees in a trace (tool steps carry them)."""
    return sum(s.cost_usd for s in r.steps if s.kind == "tool")


def _searches(r: TraceRow) -> int:
    return sum(int((s.detail or {}).get("searches", 0)) for s in r.steps if s.kind == "tool")


def _transcription(r: TraceRow) -> float:
    return sum(s.cost_usd for s in r.steps if s.kind == "transcribe")


def trace_profile(r: TraceRow) -> str:
    """The serving profile that answered: steps record it unless it was the default."""
    for s in r.steps:
        p = (s.detail or {}).get("profile")
        if p:
            return p
    return DEFAULT_PROFILE
