"""Traces and steps. One trace row per request, one step row per model call, tool call or
decision inside it."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


def _now() -> datetime:
    return datetime.now(UTC)


class TraceRow(Base):
    __tablename__ = "traces"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    query: Mapped[str] = mapped_column(Text)
    input_kind: Mapped[str] = mapped_column(String(8), default="text")
    mode: Mapped[str] = mapped_column(String(32))
    route: Mapped[str | None] = mapped_column(String(32))  # first route chosen
    final_route: Mapped[str | None] = mapped_column(String(32))  # route that answered
    answer: Mapped[str] = mapped_column(Text, default="")
    confidence: Mapped[float | None] = mapped_column(Float)
    low_confidence: Mapped[bool] = mapped_column(Boolean, default=False)
    reason: Mapped[str] = mapped_column(Text, default="")
    escalations: Mapped[int] = mapped_column(Integer, default=0)
    cached: Mapped[bool] = mapped_column(Boolean, default=False)
    fallback: Mapped[bool] = mapped_column(Boolean, default=False)
    used_large: Mapped[bool] = mapped_column(Boolean, default=False)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    baseline_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    status: Mapped[str] = mapped_column(String(16), default="ok")
    # Anonymous browser session that asked: each visitor sees only their own traces.
    session_id: Mapped[str | None] = mapped_column(String(64), index=True)
    router_probs: Mapped[dict | None] = mapped_column(JSON)
    sources: Mapped[list | None] = mapped_column(JSON)

    steps: Mapped[list[StepRow]] = relationship(
        back_populates="trace",
        cascade="all, delete-orphan",
        order_by="StepRow.idx",
        lazy="selectin",
    )
    feedback: Mapped[FeedbackRow | None] = relationship(
        back_populates="trace", cascade="all, delete-orphan", lazy="selectin", uselist=False
    )


class StepRow(Base):
    __tablename__ = "steps"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trace_id: Mapped[str] = mapped_column(ForeignKey("traces.id", ondelete="CASCADE"), index=True)
    idx: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(16))
    name: Mapped[str] = mapped_column(String(64))
    model: Mapped[str | None] = mapped_column(String(64))
    provider: Mapped[str | None] = mapped_column(String(16))
    rung: Mapped[int] = mapped_column(Integer, default=0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    detail: Mapped[dict | None] = mapped_column(JSON)

    trace: Mapped[TraceRow] = relationship(back_populates="steps")


class FeedbackRow(Base):
    """The asker's verdict on an answer: right or wrong. One per trace; a new one replaces it.
    Wrong answers are evicted from the cache, and labels on routed answers can retrain the
    router (scripts/retrain_router.py)."""

    __tablename__ = "feedback"

    trace_id: Mapped[str] = mapped_column(
        ForeignKey("traces.id", ondelete="CASCADE"), primary_key=True
    )
    correct: Mapped[bool] = mapped_column(Boolean)
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)

    trace: Mapped[TraceRow] = relationship(back_populates="feedback")
