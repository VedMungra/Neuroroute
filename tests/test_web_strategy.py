"""Web search strategy: search last, once per request, within a daily limit, and never for
small talk or arithmetic."""

import pytest

from neuroroute.budget import MemoryDailySpend
from neuroroute.escalation import ladder
from neuroroute.router.policy import choose_route, is_small_talk
from neuroroute.routes import trim_words
from tests.conftest import FakeWeb, make_engine

ORDER = ["small", "small_math", "small_rag", "small_web", "large", "large_rag"]
COSTS = {
    "small": 0.000054,
    "small_math": 0.000084,
    "small_rag": 0.00016,
    "small_web": 0.000132 + 0.008,
    "large": 0.000197,
    "large_rag": 0.000377,
}


def test_a_search_is_the_last_resort_not_the_fourth_cheapest_route():
    # Both reach tau: the web route used to win because it was listed before large.
    probs = dict.fromkeys(ORDER, 0.1) | {"small_web": 0.85, "large": 0.82}
    assert choose_route(probs, ORDER, 0.8)[0] == "small_web"  # config order
    assert choose_route(probs, ORDER, 0.8, costs=COSTS)[0] == "large"
    # Only the web route is likely to be right (news): it is still chosen.
    news = dict.fromkeys(ORDER, 0.2) | {"small_web": 0.83}
    assert choose_route(news, ORDER, 0.8, costs=COSTS)[0] == "small_web"


def test_near_tie_picks_the_cheaper_route_when_asked():
    probs = dict.fromkeys(ORDER, 0.3) | {"small_web": 0.73, "large_rag": 0.71, "small_rag": 0.70}
    assert choose_route(probs, ORDER, 0.8, costs=COSTS)[0] == "small_web"
    route, why = choose_route(probs, ORDER, 0.8, costs=COSTS, tie=0.05)
    assert route == "small_rag" and "cheaper" in why


def test_a_blocked_web_route_is_never_chosen():
    news = dict.fromkeys(ORDER, 0.2) | {"small_web": 0.95}
    route, _ = choose_route(news, ORDER, 0.8, costs=COSTS, blocked=("small_web",))
    assert route != "small_web"


@pytest.mark.parametrize(
    "q", ["hi", "Hello!", "Thank you.", "thanks so much", "ok", "Good morning"]
)
def test_small_talk_is_recognised(q):
    assert is_small_talk(q)


@pytest.mark.parametrize(
    "q", ["Hi, what is the capital of France?", "Thank you for the answer, but why?", "Who won?"]
)
def test_questions_are_not_small_talk(q):
    assert not is_small_talk(q)


async def test_small_talk_gets_the_smallest_model_once(cfg, gateway):
    probs = dict.fromkeys(cfg.route_names, 0.5) | {"small_web": 0.9}
    eng = make_engine(cfg, gateway, probs=probs)
    res = await eng.answer("Thank you.", "auto")
    assert res.route == "small" and res.escalations == 0
    assert not any(s["kind"] in ("tool", "sample", "verify", "escalate") for s in res.steps)


def test_a_calculator_route_escalates_with_the_calculator():
    from neuroroute.config import load_config
    from tests.conftest import ROOT

    cfg = load_config(ROOT / "config")
    assert [p.name for p in ladder(cfg, "small_math")] == ["small_math", "large_math", "top_math"]
    assert ladder(cfg, "small_rag")[-1].tools == ("rag", "web")
    assert ladder(cfg, "small_rag", web_allowed=False)[-1].tools == ("rag",)


async def test_daily_search_limit_stops_the_web_route_and_keeps_dollars_for_models(cfg, gateway):
    cfg.routing.web.daily_search_limit = 1
    cfg.routing.web.daily_search_limit_per_client = None
    probs = dict.fromkeys(cfg.route_names, 0.3) | {"small_web": 0.95}
    searches, daily = MemoryDailySpend(), MemoryDailySpend()
    eng = make_engine(cfg, gateway, probs=probs, searches=searches, daily=daily, daily_max_usd=1.0)
    web = FakeWeb()
    eng.executor.web = web

    first = await eng.answer("Who won the latest race?", "auto", client="1.2.3.4")
    assert first.route == "small_web" and len(web.calls) == 1
    assert await searches.spent() == 1
    # The dollar cap counts model calls only: the $0.008 search is limited by count instead.
    assert await daily.spent() == pytest.approx(first.cost_usd - cfg.routing.web.usd_per_search)

    second = await eng.answer("Who won the most recent final?", "auto", client="1.2.3.4")
    assert second.route != "small_web" and len(web.calls) == 1
    assert "search limit" in second.reason


async def test_per_visitor_search_limit_leaves_others_searching(cfg, gateway):
    cfg.routing.web.daily_search_limit = None
    cfg.routing.web.daily_search_limit_per_client = 1
    probs = dict.fromkeys(cfg.route_names, 0.3) | {"small_web": 0.95}
    eng = make_engine(cfg, gateway, probs=probs, searches=MemoryDailySpend())
    eng.executor.web = FakeWeb()
    assert (await eng.answer("Latest news one?", "auto", client="a")).route == "small_web"
    assert (await eng.answer("Latest news two?", "auto", client="a")).route != "small_web"
    assert (await eng.answer("Latest news three?", "auto", client="b")).route == "small_web"


def test_long_results_are_cut_at_a_word():
    text = "word " * 300
    cut = trim_words(text, 600)
    assert len(cut) <= 602 and cut.endswith(" …") and "wor …" not in cut
    assert trim_words("short", 600) == "short"
    assert trim_words(text, None) == text
