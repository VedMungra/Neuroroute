import pytest

from neuroroute.tools.calculator import CalcError, evaluate, extract_expression, format_number


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        ("2 + 3 * 4", 14),
        ("(48 + 48 * 3) * 2.5", 480),
        ("1,000 / 8", 125),
        ("2 ** 10", 1024),
        ("-5 + abs(-3)", -2),
        ("17 // 5 + 17 % 5", 5),
        ("round(10 / 3, 2)", 3.33),
        ("$12 * 3", 36),
        ("3 × 4 ÷ 2", 6),
    ],
)
def test_evaluates_arithmetic(expr, value):
    assert evaluate(expr) == pytest.approx(value)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",
        "open('x')",
        "[1, 2, 3]",
        "a + 1",
        "(lambda: 1)()",
        "9 ** 9 ** 9",
        "1 / 0",
        "'a' * 3",
        "x" * 400,
    ],
)
def test_rejects_anything_else(expr):
    with pytest.raises(CalcError):
        evaluate(expr)


def test_extract_and_format():
    assert extract_expression("Think... <expr>(3+4)*2</expr>\nAnswer: 14") == "(3+4)*2"
    assert extract_expression("no expression") is None
    assert format_number(14.0) == "14"
    assert format_number(2.5) == "2.5"
