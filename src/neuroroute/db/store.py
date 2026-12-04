"""Trace storage and the dashboard's aggregate metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any, Protocol

import numpy as np
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from neuroroute.db.models import Base, StepRow, TraceRow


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

    async def metrics(self, window: int = 1000) -> dict[str, Any]:
        recent = await self.recent(window)
        if not recent:
            return {"requests": 0}
        # Failed requests have no answer: they count as errors, not as savings.
        rows = [r for r in recent if r.status == "ok"]
        errors = len(recent) - len(rows)
        n = len(rows)
        async with self.session() as s:
            fb = await s.execute(
                select(StepRow.provider).where(StepRow.kind == "fallback").limit(10000)
            )
            fallbacks = Counter(p or "?" for p in fb.scalars())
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
        base = sum(r.baseline_cost_usd for r in rows)
        mix = Counter(r.final_route or "none" for r in rows)
        return {
            "requests": len(recent),
            "answered": n,
            "errors": errors,
            "error_rate": errors / len(recent),
            "cost_usd": round(cost, 6),
            "baseline_cost_usd": round(base, 6),
            "cost_saved_usd": round(base - cost, 6),
            "cost_saved_pct": round(100 * (base - cost) / base, 1) if base else None,
            "avg_cost_usd": cost / n,
            "p50_ms": float(np.percentile(lat, 50)),
            "p95_ms": float(np.percentile(lat, 95)),
            "escalation_rate": sum(r.escalations > 0 for r in rows) / n,
            "large_avoided_rate": sum(not r.used_large for r in rows) / n,
            "cache_hit_rate": sum(r.cached for r in rows) / n,
            "low_confidence_rate": sum(r.low_confidence for r in rows) / n,
            "route_mix": {k: v / n for k, v in mix.most_common()},
            "fallbacks_by_provider": dict(fallbacks),
            "window": len(recent),
        }
