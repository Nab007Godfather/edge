import json, math, argparse
from edge_agent.agent.loop import Agent
from edge_agent.model.llm import LLM
from edge_agent.tools.builtin import build_registry
from eval.loader import load

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0: return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return p, max(0.0, center-half), min(1.0, center+half)

def run(model_path: str, use_grammar: bool, limit: int | None = None) -> dict:
    items = load()
    if limit: items = items[:limit]
    llm = LLM(model_path)
    agent = Agent(llm, build_registry(), use_grammar=use_grammar)

    n = len(items)
    correct_tool = 0
    correct_args = 0
    valid_json = 0
    # no-tool precision: among items where no tool was called, how many *should* have been no-tool
    nt_pred_pos = 0
    nt_true_pos = 0
    failures = []

    for it in items:
        out = agent.step(it.prompt)
        trace = out["trace"]
        called = trace[0]["tool_call"] if trace else None
        pred_tool = called["tool"] if called else None
        pred_args = called["arguments"] if called else None

        # valid JSON: for tool items, was a parseable call produced?
        if called is not None:
            valid_json += 1

        tool_ok = pred_tool == it.expected_tool
        args_ok = tool_ok and (pred_args == (it.expected_args or {}))
        correct_tool += int(tool_ok)
        correct_args += int(args_ok)

        if pred_tool is None:
            nt_pred_pos += 1
            if it.expected_tool is None:
                nt_true_pos += 1

        if not args_ok:
            failures.append({"id": it.id, "category": it.category,
                             "expected_tool": it.expected_tool,
                             "pred_tool": pred_tool,
                             "expected_args": it.expected_args,
                             "pred_args": pred_args,
                             "reply": out["reply"][:200]})

    tool_acc = wilson(correct_tool, n)
    args_acc = wilson(correct_args, n)
    json_rate = wilson(valid_json, sum(1 for i in items if i.expected_tool))
    nt_prec = wilson(nt_true_pos, nt_pred_pos) if nt_pred_pos else (0.0, 0.0, 0.0)

    return {
        "model": model_path, "grammar": use_grammar, "n": n,
        "tool_selection_accuracy": tool_acc,
        "exact_argument_match": args_acc,
        "valid_json_rate": json_rate,
        "no_tool_precision": nt_prec,
        "failures": failures,
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = run(a.model, use_grammar=not a.no_grammar, limit=a.limit)
    print(json.dumps({k: v for k, v in res.items() if k != "failures"}, indent=2))
    if a.out:
        with open(a.out, "w") as f: json.dump(res, f, indent=2)
