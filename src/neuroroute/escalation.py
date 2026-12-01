"""The escalation ladder.

Rung 0: the route the router chose.
Rung 1: the same tool with the large model (small + RAG becomes large + RAG).
Rung 2: the top model from a different provider, with retrieval and web context together.
"""

from __future__ import annotations

from neuroroute.config import AppConfig
from neuroroute.routes import Plan, plan_for_route


def ladder(cfg: AppConfig, route: str) -> list[Plan]:
    esc = cfg.routing.escalation
    rung0 = plan_for_route(cfg, route)
    plans = [rung0]
    if rung0.tier == "small":
        tools = rung0.tools
        suffix = "_" + "_".join(tools) if tools else ""
        plans.append(Plan(f"{esc.rung1_tier}{suffix}", esc.rung1_tier, tools))
    top_tools = tuple(esc.rung2_tools)
    plans.append(
        Plan(
            f"{esc.rung2_tier}_" + "_".join(top_tools) if top_tools else esc.rung2_tier,
            esc.rung2_tier,
            top_tools,
        )
    )
    return plans[: esc.max_rungs + 1]
