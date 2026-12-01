"""Policy: the cheapest route whose predicted success is at least tau; otherwise the route
with the highest predicted success."""

from __future__ import annotations


def choose_route(probs: dict[str, float], cost_order: list[str], tau: float) -> tuple[str, str]:
    for r in cost_order:
        if r in probs and probs[r] >= tau:
            return r, f"cheapest route with p ≥ τ ({probs[r]:.2f} ≥ {tau:.2f})"
    best = max(probs, key=lambda r: (probs[r], -cost_order.index(r)))
    return best, f"no route reached τ={tau:.2f}; highest p ({probs[best]:.2f})"
