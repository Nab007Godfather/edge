"""Evaluation harness for the agent.

Metrics (all with Wilson 95% CIs):
  task_accuracy          right decision end-to-end: correct tool AND correct args,
                         or correctly no tool                         (all items)
  tool_selection_acc     first tool chosen == expected (None == no tool) (all items)
  argument_accuracy      correct tool and args                       (tool items)
  valid_json_rate        first attempts that tried a tool call and parsed
  schema_valid_rate      emitted tool calls that passed argument validation
  no_tool_precision/recall  for the "answer directly / ask" decision

Usage:
  python -m eval.harness --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --out eval/results/q4.json
  python -m eval.harness --model ... --no-grammar
  python -m eval.harness --model ... --baseline eval/baselines/x.json --max-drop 0.05   # CI gate
  python -m eval.harness --model ... --split test --format native --few-shot   # held-out test
  python -m eval.harness --model ... --router prob --router-threshold 0.9
  python -m eval.harness --model ... --lora train/out/adapter.gguf

Tune on --split dev only; run --split test once per configuration you report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from edge_agent.agent.loop import Agent
from edge_agent.schemas import ToolResult
from edge_agent.sysinfo import environment
from edge_agent.tools.builtin import build_registry
from edge_agent.tools.registry import ToolRegistry
from eval.loader import EvalItem, load
from eval.scoring import call_correct, wilson

GATED_METRICS = ("task_accuracy", "tool_selection_accuracy")
# dev: the 120 items prompts and tools were iterated against. test: held out;
# never change prompts or tools because of a test result.
SPLITS = {"dev": "eval/dataset.jsonl", "test": "eval/test.jsonl"}


def classify_failure(it: EvalItem, first_status: str, pred_tool: str | None,
                     tool_ok: bool, result: dict | None) -> str:
    if first_status == "invalid" and pred_tool is None:
        return "invalid_json"
    if result and result.get("error_kind") == "unknown_tool":
        return "hallucinated_tool"
    if it.expected_tool is None:
        return "spurious_tool_call"
    if pred_tool is None:
        return "missed_tool_call"
    if not tool_ok:
        return "wrong_tool"
    if result and result.get("error_kind") == "invalid_args":
        return "schema_violation"
    return "wrong_arguments"


def run_items(agent: Agent, registry: ToolRegistry, items: list[EvalItem],
              progress: bool = True, full_turn: bool = True) -> dict[str, Any]:
    """Score each item. With full_turn=False the turn stops right after the
    first tool executes (only the first decision is scored, so the final
    prose answer is skipped to save time)."""
    counts: Counter = Counter()
    per_cat: dict[str, Counter] = defaultdict(Counter)
    failures: list[dict] = []
    latencies: list[float] = []
    records: list[dict] = []

    for idx, it in enumerate(items, 1):
        t0 = time.perf_counter()
        out = agent.step(it.prompt, stop_after_tool=not full_turn)
        dt = time.perf_counter() - t0
        latencies.append(dt)

        calls = [t for t in out["trace"] if t.get("tool_call")]
        first = calls[0] if calls else None
        pred_tool = first["tool_call"]["tool"] if first else None
        pred_args = first["tool_call"]["arguments"] if first else {}
        pred_result = ToolResult(**first["result"]) if first else None
        first_status = out["attempts"][0] if out["attempts"] else "prose"

        tool_ok = pred_tool == it.expected_tool
        if it.expected_tool is None:
            args_ok = tool_ok
        else:
            args_ok = tool_ok and call_correct(registry, it.expected_tool,
                                               it.expected_args or {}, pred_args, pred_result)
        counts["tool_ok"] += tool_ok
        counts["task_ok"] += args_ok
        if it.expected_tool:
            counts["args_ok"] += args_ok

        # Format metrics are about what the model emitted.
        if first_status in ("tool", "invalid"):
            counts["attempted_call"] += 1
            counts["parsed_call"] += first_status == "tool"
        for c in calls:
            counts["emitted_calls"] += 1
            kind = c["result"].get("error_kind")
            counts["schema_valid_calls"] += kind not in ("invalid_args", "unknown_tool")
            counts["hallucinated_tools"] += kind == "unknown_tool"

        if pred_tool is None:
            counts["pred_none"] += 1
            counts["pred_none_correct"] += it.expected_tool is None
        if it.expected_tool is None:
            counts["exp_none"] += 1

        cat = per_cat[it.category]
        cat["n"] += 1
        cat["tool_ok"] += tool_ok
        cat["task_ok"] += args_ok

        failure = None
        if not args_ok:
            failure = classify_failure(it, first_status, pred_tool, tool_ok,
                                       first["result"] if first else None)
            failures.append({
                "id": it.id, "category": it.category, "failure": failure,
                "expected_tool": it.expected_tool, "pred_tool": pred_tool,
                "expected_args": it.expected_args, "pred_args": pred_args,
                "first_attempt": first_status,
                "route": (out.get("routes") or [None])[0], "reply": (out["reply"] or "")[:200],
            })
        records.append({"id": it.id, "task_ok": bool(args_ok), "tool_ok": bool(tool_ok),
                        "expected_tool": it.expected_tool, "pred_tool": pred_tool,
                        "route": (out.get("routes") or [None])[0],
                        "latency_s": round(dt, 3)})
        if progress:
            mark = "ok " if args_ok else f"FAIL {failure}"
            print(f"[{idx:3d}/{len(items)}] {it.id:4s} {dt:6.1f}s  {mark}", file=sys.stderr, flush=True)

    n = len(items)
    n_tool = sum(1 for i in items if i.expected_tool)
    return {
        "n": n,
        "n_tool_items": n_tool,
        "n_no_tool_items": n - n_tool,
        "task_accuracy": wilson(counts["task_ok"], n),
        "tool_selection_accuracy": wilson(counts["tool_ok"], n),
        "argument_accuracy": wilson(counts["args_ok"], n_tool),
        "valid_json_rate": wilson(counts["parsed_call"], counts["attempted_call"]),
        "schema_valid_rate": wilson(counts["schema_valid_calls"], counts["emitted_calls"]),
        "hallucinated_tool_calls": counts["hallucinated_tools"],
        "no_tool_precision": wilson(counts["pred_none_correct"], counts["pred_none"]),
        "no_tool_recall": wilson(counts["pred_none_correct"], counts["exp_none"]),
        "latency_s": {
            "p50": round(statistics.median(latencies), 3) if latencies else 0.0,
            "p95": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 3) if latencies else 0.0,
            "total": round(sum(latencies), 1),
        },
        "per_category": {
            c: {"n": v["n"], "tool_acc": round(v["tool_ok"] / v["n"], 4),
                "task_acc": round(v["task_ok"] / v["n"], 4)}
            for c, v in sorted(per_cat.items())
        },
        "failure_counts": dict(Counter(f["failure"] for f in failures).most_common()),
        "failures": failures,
        "items": records,
    }


def evaluate(model_path: str, use_grammar: bool, limit: int | None = None,
             dataset: str = "eval/dataset.jsonl", n_threads: int | None = None,
             seed: int = 0, categories: list[str] | None = None,
             full_turn: bool = False, router: str = "off", router_threshold: float = 0.9,
             call_format: str = "legacy", few_shot: bool = False,
             lora_path: str | None = None) -> dict:
    from edge_agent.model.llm import LLM

    items = load(dataset)
    if categories:
        items = [i for i in items if i.category in categories]
    if limit:
        items = items[:limit]

    llm = LLM(model_path, n_threads=n_threads, seed=seed, lora_path=lora_path)
    with tempfile.TemporaryDirectory() as tmp:
        registry = build_registry(Path(tmp) / "workspace")
        agent = Agent(llm, registry, use_grammar=use_grammar, router=router,
                      router_threshold=router_threshold, call_format=call_format,
                      few_shot=few_shot, temperature=0.0)
        res = run_items(agent, registry, items, full_turn=full_turn)

    return {
        "model": os.path.basename(model_path),
        "model_size_gb": round(os.path.getsize(model_path) / 1e9, 2),
        "grammar": use_grammar,
        "router": agent.router,
        "router_threshold": router_threshold if agent.router == "prob" else None,
        "call_format": call_format,
        "few_shot": few_shot,
        "lora": os.path.basename(lora_path) if lora_path else None,
        "full_turn": full_turn,
        "dataset": dataset,
        "dataset_sha256": hashlib.sha256(Path(dataset).read_bytes()).hexdigest()[:16],
        "seed": seed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "env": environment(llm.n_threads),
        **res,
    }


def gate(res: dict, baseline_path: str, max_drop: float) -> list[str]:
    """Return a list of regressions vs. the baseline (empty == pass)."""
    base = json.loads(Path(baseline_path).read_text())
    problems = []
    if base.get("dataset_sha256") != res.get("dataset_sha256"):
        problems.append("dataset changed since baseline: regenerate the baseline")
    if base.get("n") != res.get("n"):
        problems.append(f"item count differs from baseline ({res.get('n')} vs {base.get('n')})")
    for m in GATED_METRICS:
        b, r = base[m]["p"], res[m]["p"]
        if r < b - max_drop:
            problems.append(f"{m} dropped {100 * (b - r):.1f} pts ({100 * b:.1f}% -> {100 * r:.1f}%), "
                            f"allowed {100 * max_drop:.1f}")
    return problems


def _fmt(ci: dict[str, float]) -> str:
    return (f"{ci['p'] * 100:5.1f}%  (95% CI {ci['lo'] * 100:4.1f}-{ci['hi'] * 100:4.1f}%,"
            f" {ci['k']}/{ci['n']})")


def print_report(res: dict) -> None:
    print(f"\nmodel   : {res['model']}  grammar={res['grammar']}  router={res.get('router')}"
          f"  format={res.get('call_format')}  few_shot={res.get('few_shot')}  lora={res.get('lora')}")
    print(f"n       : {res['n']}  (tool={res['n_tool_items']}, no-tool={res['n_no_tool_items']})")
    for key in ("task_accuracy", "tool_selection_accuracy", "argument_accuracy",
                "valid_json_rate", "schema_valid_rate", "no_tool_precision", "no_tool_recall"):
        print(f"{key:24s}: {_fmt(res[key])}")
    print(f"{'hallucinated tool calls':24s}: {res['hallucinated_tool_calls']}")
    lat = res["latency_s"]
    print(f"{'latency per item':24s}: p50 {lat['p50']}s  p95 {lat['p95']}s  total {lat['total']}s")
    print("\nper category:")
    for c, v in res["per_category"].items():
        print(f"  {c:13s} n={v['n']:3d}  tool={v['tool_acc'] * 100:5.1f}%  task={v['task_acc'] * 100:5.1f}%")
    if res["failure_counts"]:
        print("\nfailures:", ", ".join(f"{k}={v}" for k, v in res["failure_counts"].items()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--router", choices=["off", "generate", "prob"], default="off",
                    help="tool/none routing step (grammar mode only)")
    ap.add_argument("--router-threshold", type=float, default=0.9,
                    help="prob router: minimum probability to force the top tool")
    ap.add_argument("--format", dest="call_format", choices=["legacy", "native"],
                    default="legacy", help="tool-call JSON format and prompt layout")
    ap.add_argument("--few-shot", action="store_true", help="worked examples in the prompt")
    ap.add_argument("--lora", default=None, help="GGUF LoRA adapter to apply")
    ap.add_argument("--split", choices=["dev", "test"], default=None,
                    help="dev = eval/dataset.jsonl (tuned on), test = eval/test.jsonl (held out)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--category", action="append", help="only these categories (repeatable)")
    ap.add_argument("--dataset", default="eval/dataset.jsonl")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-turn", action="store_true",
                    help="also generate the final answer after tool calls (slower; same scores)")
    ap.add_argument("--out", default=None, help="write full JSON results here")
    ap.add_argument("--failures-csv", default=None)
    ap.add_argument("--baseline", default=None, help="results JSON to gate against")
    ap.add_argument("--max-drop", type=float, default=0.05,
                    help="max allowed drop (fraction) in gated metrics vs baseline")
    a = ap.parse_args(argv)
    if a.split:
        a.dataset = SPLITS[a.split]

    res = evaluate(a.model, use_grammar=not a.no_grammar, limit=a.limit, dataset=a.dataset,
                   n_threads=a.threads, seed=a.seed, categories=a.category,
                   full_turn=a.full_turn, router=a.router,
                   router_threshold=a.router_threshold, call_format=a.call_format,
                   few_shot=a.few_shot, lora_path=a.lora)
    print_report(res)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2, default=str))
        print(f"\nwrote {a.out}")

    if a.failures_csv and res["failures"]:
        Path(a.failures_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.failures_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res["failures"][0].keys()))
            w.writeheader()
            for row in res["failures"]:
                w.writerow({k: json.dumps(v) if isinstance(v, dict) else v for k, v in row.items()})
        print(f"wrote {a.failures_csv}")

    if a.baseline:
        problems = gate(res, a.baseline, a.max_drop)
        if problems:
            print("\nEVAL GATE FAILED:\n  " + "\n  ".join(problems))
            return 1
        print(f"\neval gate passed (max drop {a.max_drop * 100:.1f} pts vs {a.baseline})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
