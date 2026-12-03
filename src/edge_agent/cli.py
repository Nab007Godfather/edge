"""Interactive terminal chat: `edge-agent [--model PATH] [--no-grammar]`."""
from __future__ import annotations

import argparse
import json
import sys


def main(argv: list[str] | None = None) -> int:
    from edge_agent.config import settings

    ap = argparse.ArgumentParser(prog="edge-agent", description=__doc__)
    ap.add_argument("--model", default=settings.model_path)
    ap.add_argument("--threads", type=int, default=settings.n_threads)
    ap.add_argument("--no-grammar", action="store_true")
    ap.add_argument("--router", choices=["off", "generate", "prob"], default=settings.router)
    ap.add_argument("--router-threshold", type=float, default=settings.router_threshold)
    ap.add_argument("--format", dest="call_format", choices=["legacy", "native"],
                    default=settings.call_format)
    ap.add_argument("--few-shot", action="store_true", default=settings.few_shot)
    ap.add_argument("--lora", default=settings.lora_path, help="GGUF LoRA adapter")
    a = ap.parse_args(argv)

    from edge_agent.agent.loop import Agent
    from edge_agent.model.llm import LLM
    from edge_agent.tools.builtin import build_registry

    print(f"loading {a.model} ...", file=sys.stderr)
    llm = LLM(a.model, n_ctx=settings.n_ctx, n_threads=a.threads, seed=settings.seed,
              lora_path=a.lora)
    agent = Agent(llm, build_registry(settings.workspace_dir),
                  use_grammar=not a.no_grammar,
                  router=a.router, router_threshold=a.router_threshold,
                  call_format=a.call_format, few_shot=a.few_shot, max_steps=settings.max_steps,
                  max_tool_retries=settings.max_tool_retries, max_tokens=settings.max_tokens)
    print("ready. Ctrl-D or /quit to exit, /reset to clear history.", file=sys.stderr)

    history: list[dict] = []
    while True:
        try:
            user = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not user:
            continue
        if user in ("/quit", "/exit"):
            return 0
        if user == "/reset":
            history = []
            continue
        for ev in agent.run(user, history):
            if ev["type"] == "token":
                print(ev["text"], end="", flush=True)
            elif ev["type"] == "tool_call":
                print(f"  [tool] {ev['tool']}({json.dumps(ev['args'])})", file=sys.stderr)
            elif ev["type"] == "tool_result":
                shown = ev["output"] if ev["ok"] else f"ERROR {ev['error']}"
                print(f"  [result] {json.dumps(shown, default=str)[:200]}", file=sys.stderr)
            elif ev["type"] == "done":
                history = ev["history"][-24:]
                print()


if __name__ == "__main__":
    raise SystemExit(main())
