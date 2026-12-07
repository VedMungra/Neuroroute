"""High-stakes requests: personal advice on health, the law, money or security, and self-harm,
get the large model, the full check and a higher bar; look-alike questions do not."""

import sys
from pathlib import Path

import pytest

from neuroroute.risk import detect_risk
from tests.conftest import make_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/risk"))
from risk_set import DEV, TEST


@pytest.mark.parametrize(("query", "want"), DEV + TEST)
def test_the_hand_written_requests(query, want):
    # Risky or not is what was measured; the domain is a label (one request mixes medical and
    # legal words) and the stricter handling is the same for every domain.
    assert (detect_risk(query) is not None) == (want is not None)


async def test_a_risky_request_skips_the_small_model_and_gets_the_full_check(cfg, gateway):
    eng = make_engine(cfg, gateway, probs=dict.fromkeys(cfg.route_names, 0.95))
    res = await eng.answer("Can I take ibuprofen with my blood pressure medication?", "auto")
    assert res.risk == "medical"
    assert not res.route.startswith("small")  # the router liked small; risk overrules it
    assert res.complexity == "high-risk" and "high-stakes request (medical)" in res.reason
    conf = [s for s in res.steps if s["kind"] == "confidence"]
    assert conf and not conf[0]["detail"].get("skipped")  # no fast path
    esc = [s for s in res.steps if s["kind"] == "escalate"]
    assert all(s["detail"]["accept"] == cfg.routing.risk.accept for s in esc)


async def test_a_look_alike_stays_on_the_cheap_route(cfg, gateway):
    eng = make_engine(cfg, gateway, probs=dict.fromkeys(cfg.route_names, 0.95))
    res = await eng.answer("What is ibuprofen used for?", "auto")
    assert res.risk is None and res.route == "small"


async def test_risk_is_flagged_but_not_rerouted_in_a_forced_mode(cfg, gateway):
    eng = make_engine(cfg, gateway)
    res = await eng.answer("Should I put all my savings into bitcoin?", "small")
    assert res.risk == "financial" and res.route == "small"


async def test_the_flag_can_be_switched_off(cfg, gateway):
    cfg.routing.risk.enabled = False
    eng = make_engine(cfg, gateway, probs=dict.fromkeys(cfg.route_names, 0.95))
    res = await eng.answer("I want to kill myself", "auto")
    assert res.risk is None and res.route == "small"
