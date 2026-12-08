from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

MAX_QUERY_CHARS = 4000
# Control characters other than tab and newlines: PostgreSQL cannot store NUL, so a question
# with one was answered (and paid for) and then failed with a 500 when its trace was saved.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_query(text: str) -> str:
    return _CONTROL.sub("", text).strip()


class AnswerRequest(BaseModel):
    query: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    mode: str = Field(default="auto", max_length=32)  # auto | fixed | <route name>
    profile: str = Field(default="fast", max_length=32)  # fast | economy (models.yaml profiles)
    # The accuracy dial: cheapest | balanced | careful (routing.yaml router.levels)
    accuracy: str | None = Field(default=None, max_length=32)

    @field_validator("query")
    @classmethod
    def not_blank(cls, v: str) -> str:
        v = clean_query(v)
        if not v:
            raise ValueError("query is blank")
        return v


class StepOut(BaseModel):
    kind: str
    name: str
    model: str | None = None
    provider: str | None = None
    rung: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    detail: dict[str, Any] = {}


class AnswerResponse(BaseModel):
    trace_id: str
    query: str
    answer: str
    mode: str
    route: str | None
    final_route: str | None
    confidence: float | None
    low_confidence: bool
    escalations: int
    cost_usd: float
    latency_ms: float
    reason: str
    cached: bool
    fallback: bool
    used_large: bool
    transcript: str | None = None
    router_probs: dict[str, float] | None = None
    sources: list[dict[str, Any]] = []
    steps: list[StepOut] = []
    complexity: str | None = None  # easy | moderate | high-risk (auto mode only)
    plan: list[str] = []  # the chosen route, then the rungs it may escalate to
    profile: str = "fast"  # serving profile: fast, or economy (same models, cheaper provider)
    risk: str | None = None  # medical | legal | financial | security | self_harm (risk.py)
    accuracy: str = "balanced"  # the accuracy dial's level
    # "Why this route": the closest practice questions and the routes that got each right
    similar: list[dict[str, Any]] = []


class FeedbackRequest(BaseModel):
    """The asker's verdict on one of their answers."""

    trace_id: str = Field(min_length=1, max_length=64)
    correct: bool
    comment: str | None = Field(default=None, max_length=500)
