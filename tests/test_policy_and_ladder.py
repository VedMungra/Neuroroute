from neuroroute.escalation import ladder
from neuroroute.router.model import HeuristicRouter
from neuroroute.router.policy import choose_route

ORDER = ["small", "small_math", "small_rag", "small_web", "large", "large_rag"]


def test_picks_cheapest_route_above_tau():
    probs = {
        "small": 0.5,
        "small_math": 0.9,
        "small_rag": 0.95,
        "small_web": 0.2,
        "large": 0.99,
        "large_rag": 0.99,
    }
    route, why = choose_route(probs, ORDER, 0.7)
    assert route == "small_math"
    assert "cheapest" in why


def test_falls_back_to_highest_probability():
    probs = dict.fromkeys(ORDER, 0.3) | {"large": 0.6}
    route, why = choose_route(probs, ORDER, 0.7)
    assert route == "large"
    assert "no route reached" in why


def test_tie_breaks_to_cheaper():
    probs = dict.fromkeys(ORDER, 0.5)
    assert choose_route(probs, ORDER, 0.9)[0] == "small"


def test_ladder_small_rag(cfg):
    plans = ladder(cfg, "small_rag")
    assert [(p.tier, p.tools) for p in plans] == [
        ("small", ("rag",)),
        ("large", ("rag",)),
        ("top", ("rag", "web")),
    ]


def test_ladder_large_skips_rung1(cfg):
    plans = ladder(cfg, "large")
    assert [p.tier for p in plans] == ["large", "top"]


def test_ladder_respects_max_rungs(cfg):
    cfg.routing.escalation.max_rungs = 1
    assert len(ladder(cfg, "small")) == 2


async def test_heuristic_router_signals(cfg):
    r = HeuristicRouter(cfg.route_names)
    math = await r.predict("Tom has 3 apples and buys 5 more each day for 4 days. How many?")
    assert choose_route(math, cfg.route_names, 0.7)[0] == "small_math"
    news = await r.predict("Who won the election held this week?")
    assert choose_route(news, cfg.route_names, 0.7)[0] == "small_web"
    doc = await r.predict("According to the passage, when was the bridge built?")
    assert choose_route(doc, cfg.route_names, 0.7)[0] == "small_rag"
