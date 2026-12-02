"""Scoring rules for the eval harness (pure functions, unit-tested)."""
from __future__ import annotations

import math
from typing import Any

from edge_agent.schemas import ToolResult
from edge_agent.tools.registry import ToolRegistry
from edge_agent.tools.units import normalize_unit


def _norm(v: Any) -> Any:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        return " ".join(v.strip().strip("'\"").lower().split())
    return v


def _num_eq(a: Any, b: Any) -> bool:
    try:
        return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def _unit_eq(a: Any, b: Any) -> bool:
    try:
        return normalize_unit(str(a)) == normalize_unit(str(b))
    except ValueError:
        return False


def args_match(tool: str, expected: dict, predicted: dict) -> bool:
    """Every expected key must match (normalized); extra optional keys are allowed."""
    for k, ev in expected.items():
        if k not in predicted:
            return False
        pv = predicted[k]
        if tool == "convert_units" and k in ("from_unit", "to_unit"):
            ok = _unit_eq(ev, pv)
        elif isinstance(ev, (int, float)) and not isinstance(ev, bool):
            ok = _num_eq(ev, pv)
        elif tool == "file_io" and k == "content":
            e, p = _norm(ev), _norm(pv)
            ok = isinstance(p, str) and (e == p or e in p)
        elif tool == "file_io" and k == "path":
            ok = _norm(ev).lstrip("./") == _norm(str(pv)).lstrip("./")
        elif tool == "calculator" and k == "expression":
            ok = "".join(str(ev).split()) == "".join(str(pv).split())
        else:
            ok = _norm(ev) == _norm(pv)
        if not ok:
            return False
    return True


def _rows_contained(expected_rows: list, predicted_rows: list) -> bool:
    """SQL execution match: same set of rows, extra predicted columns allowed."""
    def canon(v):
        return round(v, 4) if isinstance(v, float) else (_norm(v) if isinstance(v, str) else v)

    exp = {tuple(canon(v) for v in r) for r in expected_rows}
    pred = [[canon(v) for v in r] for r in predicted_rows]
    pred_unique = {tuple(r) for r in pred}
    if len(exp) != len(pred_unique):
        return False
    unused = list(pred_unique)
    for er in exp:
        for i, pr in enumerate(unused):
            if all(any(_num_eq(e, p) if isinstance(e, (int, float)) else e == p for p in pr)
                   for e in er):
                unused.pop(i)
                break
        else:
            return False
    return True


def outputs_equivalent(tool: str, expected: ToolResult, predicted: ToolResult) -> bool:
    if not (expected.ok and predicted.ok):
        return False
    e, p = expected.output, predicted.output
    if tool == "calculator":
        return _num_eq(e, p)
    if tool == "convert_units":
        return e["to_unit"] == p["to_unit"] and _num_eq(e["result"], p["result"])
    if tool == "sql_query":
        return _rows_contained(e["rows"], p["rows"])
    if tool == "search_docs":
        return bool(e) and bool(p) and e[0]["id"] == p[0]["id"]
    if tool == "get_weather":
        return e["city"] == p["city"] and e["temperature_unit"] == p["temperature_unit"]
    return False


# Tools where executing both calls and comparing results is safe and meaningful.
EXEC_EQUIVALENCE = {"calculator", "convert_units", "sql_query", "search_docs", "get_weather"}


def call_correct(registry: ToolRegistry, tool: str, expected_args: dict,
                 predicted_args: dict, predicted_result: ToolResult) -> bool:
    if args_match(tool, expected_args, predicted_args):
        return True
    if tool in EXEC_EQUIVALENCE:
        return outputs_equivalent(tool, registry.call(tool, expected_args), predicted_result)
    if tool == "file_io" and expected_args.get("action") in ("read", "list"):
        exp = registry.call(tool, expected_args)
        return (predicted_args.get("action") == expected_args["action"]
                and exp.ok and predicted_result.ok and exp.output == predicted_result.output)
    return False


def wilson(k: int, n: int, z: float = 1.96) -> dict[str, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return {"p": 0.0, "lo": 0.0, "hi": 0.0, "k": 0, "n": 0}
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"p": p, "lo": max(0.0, center - half), "hi": min(1.0, center + half), "k": k, "n": n}
