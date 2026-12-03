"""Quick check of the model-dependent features on a real GGUF (about 1-2 min on CPU).

    python scripts/smoke_structured.py --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf
    python scripts/smoke_structured.py --model ... --lora train/out/adapter.gguf

Prints, for a few prompts: the raw constrained output in each call format,
whether it parses and executes, and the probability router's scores. Use it
before a full eval run; it is a smoke test, not a measurement.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from edge_agent.agent.loop import Agent, parse_tool_call  # noqa: E402
from edge_agent.model.llm import LLM  # noqa: E402
from edge_agent.tools.builtin import build_registry  # noqa: E402

PROMPTS = [
    "List the names of employees based in Berlin.",
    "What's the weather in Cairo?",
    "How many vacation days do employees get per year?",
    "Convert 10 km to miles.",
    "What is the capital of France?",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora", default=None)
    ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()

    llm = LLM(a.model, n_threads=a.threads, lora_path=a.lora)
    with tempfile.TemporaryDirectory() as tmp:
        reg = build_registry(Path(tmp) / "ws")
        for fmt in ("legacy", "native"):
            agent = Agent(llm, reg, call_format=fmt, few_shot=True, router="prob")
            print(f"\n=== format={fmt} few_shot=True ===")
            for q in PROMPTS:
                msgs = agent._messages([{"role": "user", "content": q}])
                raw = llm.chat(msgs, grammar=agent.grammar, max_tokens=160)
                status, call = parse_tool_call(raw, allow_preamble=True)
                print(f"\n> {q}\n  raw   : {raw[:200]!r}\n  parsed: {status}", end="")
                if call:
                    res = reg.call(call.tool, call.arguments)
                    print(f" -> {call.tool} ok={res.ok} {str(res.output or res.error)[:100]}", end="")
                route = agent._route_prob([{"role": "user", "content": q}])
                if route:
                    top3 = sorted(route["probs"].items(), key=lambda kv: -kv[1])[:3]
                    print(f"\n  router: {top3} override@0.9={route['override']}", end="")
                else:
                    print("\n  router: unavailable (scoring failed)", end="")
                print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
