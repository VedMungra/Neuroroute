"""In-memory trace of one request. Every model call, tool call and decision is a Step."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Step:
    kind: str  # route | sample | verify | tool | escalate | fallback | transcribe | cache | budget
    name: str
    model: str | None = None
    provider: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    rung: int = 0
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Trace:
    query: str
    mode: str
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    started: float = field(default_factory=time.perf_counter)
    steps: list[Step] = field(default_factory=list)
    session: str | None = None  # anonymous browser session that asked
    # Per-request scratch space, never stored: web results found at rung 0 are reused by the
    # escalation rungs instead of being searched (and paid for) again.
    memo: dict[str, Any] = field(default_factory=dict, repr=False)

    def add(self, step: Step) -> Step:
        self.steps.append(step)
        return step

    @property
    def cost_usd(self) -> float:
        """Everything this request cost: model calls and tool fees (web search)."""
        return sum(s.cost_usd for s in self.steps)

    @property
    def model_cost_usd(self) -> float:
        """Model calls only (answers, samples, verifier, transcription): what the per-request
        cap limits, as it did when the benchmark ran."""
        return sum(s.cost_usd for s in self.steps if s.kind != "tool")

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started) * 1000
