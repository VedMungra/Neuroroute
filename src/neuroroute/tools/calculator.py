"""Safe arithmetic. Walks the AST and allows only numbers, arithmetic operators and a few
functions. No eval: sympy's parser runs eval on its input, so a whitelist is safer."""

from __future__ import annotations

import ast
import math
import operator
import re

_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "floor": math.floor,
    "ceil": math.ceil,
}
MAX_LEN = 300
MAX_EXP = 100
MAX_ABS = 1e15


class CalcError(ValueError):
    pass


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if not math.isfinite(node.value) or abs(node.value) > MAX_ABS:
            raise CalcError("number out of range")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_EXP or abs(left) > MAX_ABS):
            raise CalcError("exponent too large")
        try:
            out = _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError as e:
            raise CalcError("division by zero") from e
        if isinstance(out, complex) or abs(out) > MAX_ABS:
            raise CalcError("result out of range")
        return out
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        args = [_eval(a) for a in node.args]
        try:  # wrong arity, sqrt(-1), round(x, 10**6): the model's mistake, not a crash
            out = _FUNCS[node.func.id](*args)
        except (TypeError, ValueError, OverflowError) as e:
            raise CalcError(f"{node.func.id}: {e}") from e
        if not math.isfinite(out) or abs(out) > MAX_ABS:
            raise CalcError("result out of range")
        return out
    raise CalcError(f"not allowed: {type(node).__name__}")


def evaluate(expr: str) -> float:
    expr = expr.strip().replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)  # 1,000 -> 1000
    expr = expr.replace("$", "")
    if len(expr) > MAX_LEN:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"syntax error: {e.msg}") from e
    return _eval(tree)


def format_number(x: float) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    if isinstance(x, int):
        return str(x)
    return f"{x:.6g}"


_EXPR_RE = re.compile(r"<expr>(.*?)</expr>", re.S | re.I)


def extract_expression(text: str) -> str | None:
    m = _EXPR_RE.findall(text)
    return m[-1].strip() if m else None
