"""Policy: which route answers, from the router's predicted success per route.

1. The cheapest route whose predicted success is at least tau. "Cheapest" is the route's
   expected cost, web search fee included, when `costs` are given (models.yaml prices make a
   search 40 times dearer than a small-model answer); without them, the order of `cost_order`.
2. If no route reaches tau: the route with the highest predicted success, or, among routes
   within `tie` of it, the cheapest.

Routes in `blocked` are never chosen (the web route once today's search limit is used up).
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping

# Greetings, thanks and acknowledgements: not questions, so no tools, checks or escalation.
_SMALL_TALK = re.compile(
    r"^\s*(hi+|hello|hey|hiya|yo|thanks?( you)?( so much| a lot)?|thank u|thx|ty|ok(ay)?|"
    r"cool|great|nice|awesome|bye|goodbye|good (morning|afternoon|evening|night)|"
    r"how are you|who are you|what can you do)\s*[!.?]*\s*$",
    re.I,
)


def is_small_talk(query: str) -> bool:
    return bool(_SMALL_TALK.match(query or ""))


def choose_route(
    probs: dict[str, float],
    cost_order: list[str],
    tau: float,
    *,
    costs: Mapping[str, float] | None = None,
    tie: float = 0.0,
    blocked: Collection[str] = (),
) -> tuple[str, str]:
    allowed = [r for r in cost_order if r in probs and r not in blocked]
    if not allowed:  # everything blocked: fall back to every route the router scored
        allowed = [r for r in cost_order if r in probs]
    if costs:
        allowed.sort(key=lambda r: costs.get(r, float("inf")))  # stable: ties keep config order
    for r in allowed:
        if probs[r] >= tau:
            return r, f"cheapest route with p ≥ τ ({probs[r]:.2f} ≥ {tau:.2f})"
    best = max(allowed, key=lambda r: (probs[r], -allowed.index(r)))
    pick = next(r for r in allowed if probs[r] >= probs[best] - tie)  # cheapest near-best
    if pick == best:
        return best, f"no route reached τ={tau:.2f}; highest p ({probs[best]:.2f})"
    return pick, (
        f"no route reached τ={tau:.2f}; {pick} ({probs[pick]:.2f}) is within {tie:.2f} of the "
        f"best ({best}, {probs[best]:.2f}) and cheaper"
    )
