"""Evaluation harness: tool-selection acc, exact-arg match, valid-JSON rate,
no-tool precision, all with Wilson 95% CIs.

Runs against real GGUF models. Use --limit for a fast smoke run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from edge_agent.agent.loop import Agent
from edge_agent.model.llm import LLM
from edge_agent.tools.builtin import build_registry
from eval.loader import EvalItem, load


def wilson(k: int, n: int, z: float = 1.96) -> dict[str, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return {"p": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {"p": p, "lo": max(0.0, center - half), "hi": min(1.0, center + half), "n": n}


def _canonical_args(args: dict | None) -> dict:
    """Drop None values and sort keys so equality is stable."""
    if not args:
        return {}
    return {k: v for k, v in sorted(args.items()) if v is not None}


def evaluate(model_path: str, use_grammar: bool, limit: int | None = None,
             dataset: str = "eval/dataset.jsonl") -> dict:
    items: list[EvalItem] = load(dataset)
    if limit:
        items = items[:limit]

    llm = LLM(model_path)
    agent = Agent(llm, build_registry(), use_grammar=use_grammar)

    counts = Counter()
    per_category: dict[str, Counter] = defaultdict(Counter)
    failures: list[dict] = []

    n_tool_items = sum(1 for i in items if i.expected_tool)
    n_no_tool_items = sum(1 for i in items if not i.expected_tool)

    for it in items:
        out = agent.step(it.prompt)
        trace = out["trace"]
        called = trace[0]["tool_call"] if trace else None
        pred_tool = called["tool"] if called else None
        pred_args = _canonical_args(called["arguments"] if called else None)
        exp_args = _canonical_args(it.expected_args)

        if pred_tool is not None:
            counts["valid_json"] += 1

        tool_ok = pred_tool == it.expected_tool
        args_ok = tool_ok and pred_args == exp_args

        counts["tool_ok"] += int(tool_ok)
        counts["args_ok"] += int(args_ok)

        cat = it.category
        per_category[cat]["n"] += 1
        per_category[cat]["tool_ok"] += int(tool_ok)
        per_category[cat]["args_ok"] += int(args_ok)

        if pred_tool is None and it.expected_tool is None:
            counts["nt_true_pos"] += 1
        if pred_tool is None:
            counts["nt_pred_pos"] += 1

        if not args_ok:
            failures.append({
                "id": it.id,
                "category": it.category,
                "expected_tool": it.expected_tool,
                "pred_tool": pred_tool,
                "expected_args": exp_args,
                "pred_args": pred_args,
                "reply": (out["reply"] or "")[:200],
                "note": it.note,
            })

    result = {
        "model": model_path,
        "grammar": use_grammar,
        "n": len(items),
        "n_tool_items": n_tool_items,
        "n_no_tool_items": n_no_tool_items,
        "tool_selection_accuracy": wilson(counts["tool_ok"], len(items)),
        "exact_argument_match": wilson(counts["args_ok"], len(items)),
        "valid_json_rate": wilson(counts["valid_json"], n_tool_items),
        "no_tool_precision": wilson(counts["nt_true_pos"], counts["nt_pred_pos"]),
        "per_category": {
            c: {"n": v["n"], "tool_acc": v["tool_ok"] / v["n"] if v["n"] else 0.0,
                "args_acc": v["args_ok"] / v["n"] if v["n"] else 0.0}
            for c, v in per_category.items()
        },
        "failures": failures,
    }
    return result


def _fmt(ci: dict[str, float]) -> str:
    return f"{ci['p']*100:5.1f}% [{ci['lo']*100:5.1f}, {ci['hi']*100:5.1f}] n={ci['n']}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--out", default=None, help="write full JSON results here")
    ap.add_argument("--failures-csv", default=None)
    a = ap.parse_args(argv)

    res = evaluate(a.model, use_grammar=not a.no_grammar,
                   limit=a.limit, dataset=a.dataset)

    print(f"\nmodel   : {res['model']}")
    print(f"grammar : {res['grammar']}")
    print(f"n       : {res['n']}  (tool={res['n_tool_items']}, no-tool={res['n_no_tool_items']})")
    print(f"tool-selection accuracy : {_fmt(res['tool_selection_accuracy'])}")
    print(f"exact-argument match    : {_fmt(res['exact_argument_match'])}")
    print(f"valid-JSON rate         : {_fmt(res['valid_json_rate'])}")
    print(f"no-tool precision       : {_fmt(res['no_tool_precision'])}")
    print("\nper-category:")
    for c, v in sorted(res["per_category"].items()):
        print(f"  {c:14s}  n={v['n']:3d}  tool={v['tool_acc']*100:5.1f}%  args={v['args_acc']*100:5.1f}%")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))
        print(f"\nwrote {a.out}")

    if a.failures_csv and res["failures"]:
        with open(a.failures_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(res["failures"][0].keys()))
            w.writeheader()
            for row in res["failures"]:
                w.writerow(row)
        print(f"wrote {a.fail
