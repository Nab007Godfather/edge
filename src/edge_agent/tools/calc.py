"""Safe arithmetic evaluator: walks the AST instead of calling eval()."""
from __future__ import annotations

import ast
import math
import operator

_BIN = {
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
    "sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max,
    "log": math.log, "log10": math.log10, "exp": math.exp, "floor": math.floor,
    "ceil": math.ceil, "sin": math.sin, "cos": math.cos, "tan": math.tan,
}
_CONSTS = {"pi": math.pi, "e": math.e}

MAX_EXPONENT = 1000
MAX_MAGNITUDE = 1e300
MAX_LEN = 200


class CalcError(ValueError):
    pass


def _check(v):
    if isinstance(v, (int, float)) and abs(v) > MAX_MAGNITUDE:
        raise CalcError("result too large")
    return v


def _eval(node: ast.AST):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > MAX_EXPONENT or abs(left) > 1e6):
            raise CalcError("exponent too large")
        return _check(_BIN[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        return _check(_FUNCS[node.func.id](*[_eval(a) for a in node.args]))
    raise CalcError(f"unsupported expression element: {type(node).__name__}")


def evaluate(expression: str) -> int | float:
    expr = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    expr = expr.replace(",", "") if "(" not in expr else expr  # "1,000" -> "1000"
    if not expr or len(expr) > MAX_LEN:
        raise CalcError("expression empty or too long")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise CalcError(f"syntax error: {e.msg}") from e
    try:
        result = _eval(tree)
    except ZeroDivisionError as e:
        raise CalcError("division by zero") from e
    except OverflowError as e:
        raise CalcError("result too large") from e
    if isinstance(result, float):
        if math.isnan(result) or math.isinf(result):
            raise CalcError("result is not finite")
        if result.is_integer() and abs(result) < 2**53:
            return int(result)
        return round(result, 10)
    return result
