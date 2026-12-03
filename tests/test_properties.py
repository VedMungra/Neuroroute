"""Property-based tests: Hypothesis generates thousands of inputs, including hostile ones,
and checks rules that must hold for all of them."""

import itertools
import math

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from neuroroute.budget import MemoryTokenBucket, RequestBudget
from neuroroute.confidence import Calibrator, parse_probability
from neuroroute.eval.scorers import numeric_match, score, token_f1
from neuroroute.router.policy import choose_route
from neuroroute.tools.calculator import MAX_ABS, CalcError, evaluate, format_number

FAST = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])

# --- calculator: the one place model output is executed --------------------------------

ATOMS = st.integers(-10_000, 10_000).map(str) | st.floats(-1e4, 1e4, allow_nan=False).map(
    lambda x: f"{x:.3f}"
)


@st.composite
def arithmetic(draw, depth=3):
    if depth == 0 or draw(st.booleans()):
        return draw(ATOMS)
    op = draw(st.sampled_from(["+", "-", "*", "/", "//", "%"]))
    return f"({draw(arithmetic(depth - 1))} {op} {draw(arithmetic(depth - 1))})"


@FAST
@given(arithmetic())
def test_calculator_agrees_with_python_on_plain_arithmetic(expr):
    try:
        expected = eval(expr, {"__builtins__": {}})  # noqa: S307 - test oracle on safe input
    except ZeroDivisionError:
        with pytest.raises(CalcError):
            evaluate(expr)
        return
    assume(abs(expected) <= MAX_ABS)
    try:
        got = evaluate(expr)
    except CalcError:
        return  # an intermediate result went out of range; refusing is allowed
    assert math.isclose(got, expected, rel_tol=1e-9, abs_tol=1e-9)


FUNCS = ["abs", "round", "min", "max", "sqrt", "floor", "ceil", "pow", "exec", "eval"]


@FAST
@given(
    st.text(max_size=80)
    | st.builds(
        "{}({})".format,
        st.sampled_from(FUNCS),
        st.lists(ATOMS | st.just("-1e308") | st.just("1e309"), max_size=4).map(", ".join),
    )
)
def test_calculator_only_returns_numbers_or_raises_calcerror(expr):
    """Whatever the model writes, the calculator answers with a finite number or CalcError.
    Any other exception would surface as an HTTP 500."""
    try:
        out = evaluate(expr)
    except CalcError:
        return
    assert isinstance(out, int | float) and math.isfinite(out)
    assert isinstance(format_number(out), str)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",
        "().__class__.__bases__[0].__subclasses__()",
        "open('/etc/passwd').read()",
        "(lambda: 1)()",
        "[x for x in range(10**9)]",
        "9**9**9",
        "2**10000",
        "'a' * 10**9",
    ],
)
def test_calculator_refuses_code(expr):
    with pytest.raises(CalcError):
        evaluate(expr)


# --- routing policy ----------------------------------------------------------------------

ROUTES = ["small", "small_math", "small_rag", "small_web", "large", "large_rag"]


@given(
    st.lists(st.floats(0, 1), min_size=len(ROUTES), max_size=len(ROUTES)),
    st.floats(0, 1),
)
def test_policy_picks_cheapest_route_at_or_above_tau_else_most_likely(ps, tau):
    probs = dict(zip(ROUTES, ps, strict=True))
    route, reason = choose_route(probs, ROUTES, tau)
    above = [r for r in ROUTES if probs[r] >= tau]
    if above:
        assert route == above[0]
    else:
        assert probs[route] == max(ps)
    assert route in ROUTES and reason


# --- budgets -----------------------------------------------------------------------------


@given(st.floats(0, 1), st.floats(0, 1), st.floats(0.001, 1))
def test_request_budget_never_allows_spending_past_the_cap(spent, nxt, cap):
    ok, why = RequestBudget(max_usd=cap, max_ms=1e9).allows(spent, nxt)
    assert ok == (spent + nxt <= cap)
    assert ok or "cost cap" in why


@given(st.integers(1, 20), st.lists(st.floats(0, 5), max_size=40))
async def test_token_bucket_never_grants_more_than_capacity_plus_refill(capacity, gaps):
    t = {"now": 0.0}
    tb = MemoryTokenBucket(capacity, refill_per_s=1.0, clock=lambda: t["now"])
    granted = 0
    for g in gaps:
        t["now"] += g
        granted += await tb.acquire()
    assert granted <= capacity + t["now"] * 1.0 + 1e-9


# --- confidence ---------------------------------------------------------------------------


@given(st.text(max_size=200))
def test_parse_probability_is_none_or_in_unit_interval(text):
    p = parse_probability(text)
    assert p is None or 0.0 <= p <= 1.0


@FAST  # no deadline: the first example pays for importing scikit-learn
@given(st.lists(st.tuples(st.floats(0, 1), st.booleans()), min_size=8, max_size=60))
def test_calibrator_output_is_monotonic_and_bounded(pairs):
    raw, y = zip(*pairs, strict=True)
    assume(0 < sum(y) < len(y))
    cal = Calibrator().fit(list(raw), [float(v) for v in y])
    xs = sorted(raw)
    out = [cal(x) for x in xs]
    assert all(0.0 <= o <= 1.0 for o in out)
    assert all(a <= b + 1e-12 for a, b in itertools.pairwise(out))


# --- scorers ------------------------------------------------------------------------------

WORDS = st.text(alphabet=st.characters(whitelist_categories=("L", "N")), min_size=1, max_size=12)


@given(st.lists(WORDS, min_size=1, max_size=6).map(" ".join))
def test_every_category_accepts_the_gold_answer_itself(gold):
    for category in ("fact", "doc", "current"):
        assert score(category, gold, [gold])["correct"], category


@given(st.integers(-(10**9), 10**9))
def test_numeric_match_ignores_thousands_separators_and_answer_prefix(n):
    assert numeric_match(f"Answer: {n:,}", str(n))
    assert not numeric_match(f"Answer: {n + 1}", str(n))


@given(st.text(max_size=60), st.text(max_size=60))
def test_token_f1_is_symmetric_and_bounded(a, b):
    f = token_f1(a, b)
    assert 0.0 <= f <= 1.0
    assert math.isclose(f, token_f1(b, a))
