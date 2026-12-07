"""Feedback: the asker's right-or-wrong verdict on an answer.

A wrong answer is forgotten by the cache at once, so the question is answered afresh next
time. Verdicts on routed text answers are also labels for the router: "the question q, on
route r, was answered right (or wrong)". scripts/retrain_router.py adds them to the practice
questions and keeps a retrained router only if it does no worse on held-out questions.
"""

from __future__ import annotations

from typing import Any

from neuroroute.db.models import TraceRow


def router_label(row: TraceRow, routes: list[str]) -> dict[str, Any] | None:
    """The router label a verdict gives, or None when it gives none: answers from the cache,
    images (routed by rule), forced modes (not the router's choice) and escalated answers
    (the verdict is on the stronger rung, not on the route the router chose)."""
    fb = row.feedback
    if fb is None or row.cached or row.mode != "auto" or row.input_kind == "image":
        return None
    if row.status != "ok" or row.route not in routes or row.final_route != row.route:
        return None
    return {
        "query": row.query,
        "route": row.route,
        "correct": bool(fb.correct),
        "is_audio": row.input_kind == "audio",
        "trace_id": row.id,
    }
