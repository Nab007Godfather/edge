"""Latency / throughput benchmark for a GGUF model on CPU.

Measures, per prompt length:
  ttft_ms        time from submitting an N-token prompt to the first generated
                 token (= prompt prefill + 1 decode step). The KV cache is reset
                 before every run, so llama.cpp's prefix cache cannot hide prefill.
  prefill_tok_s  N / ttft
  decode_tok_s   generated tokens / time after the first token
  peak_rss_mb    peak resident memory of this process

Usage:
  python -m benchmarks.speed --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf \
      --prompt-tokens 128 512 --gen-tokens 128 --out benchmarks/results/q4.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

from edge_agent.model.llm import LLM
from edge_agent.sysinfo import environment

FILLER = (
    "Edge inference trades model size for latency. Quantization reduces the memory "
    "bandwidth needed per token, which is the bottleneck for decoding on CPUs. "
    "Prefill, in contrast, is compute bound and scales with the number of cores. "
)


def peak_rss_mb() -> float:
    try:
        import resource  # POSIX
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return kb / 1024 / (1024 if sys.platform == "darwin" else 1)
    except ImportError:
        import psutil  # Windows: peak working set
        return psutil.Process().memory_info().peak_wset / 2**20


def make_prompt(llm: LLM, n_tokens: int) -> list[int]:
    text = FILLER
    toks = llm.llm.tokenize(text.encode(), add_bos=True)
    while len(toks) < n_tokens:
        text += FILLER
        toks = llm.llm.tokenize(text.encode(), add_bos=True)
    return toks[:n_tokens]


def run_once(llm: LLM, prompt: list[int], gen_tokens: int) -> dict:
    llm.llm.reset()  # n_tokens = 0 -> no prefix reuse, full prefill every run
    t0 = time.perf_counter()
    t_first = None
    n = 0
    for _ in llm.llm.generate(prompt, temp=0.0, top_k=1, reset=True):
        n += 1
        if t_first is None:
            t_first = time.perf_counter()
        if n >= gen_tokens:
            break
    t_end = time.perf_counter()
    return {"ttft_s": t_first - t0, "decode_s": t_end - t_first, "generated": n}


def pct(values: list[float], q: float) -> float:
    v = sorted(values)
    return v[min(len(v) - 1, round(q * (len(v) - 1)))]


def bench(model_path: str, prompt_lengths: list[int], gen_tokens: int, runs: int,
          warmup: int, n_threads: int | None) -> dict:
    t = time.perf_counter()
    llm = LLM(model_path, n_ctx=max(prompt_lengths) + gen_tokens + 8, n_threads=n_threads)
    load_s = time.perf_counter() - t
    results = []
    for n_prompt in prompt_lengths:
        prompt = make_prompt(llm, n_prompt)
        ttft, decode = [], []
        for i in range(warmup + runs):
            r = run_once(llm, prompt, gen_tokens)
            if i < warmup:
                continue
            ttft.append(r["ttft_s"] * 1000)
            decode.append((r["generated"] - 1) / r["decode_s"])
            print(f"  prompt={n_prompt} run={i - warmup + 1}/{runs} ttft={ttft[-1]:.0f}ms "
                  f"decode={decode[-1]:.1f} tok/s", file=sys.stderr, flush=True)
        med_ttft = statistics.median(ttft)
        results.append({
            "prompt_tokens": n_prompt,
            "gen_tokens": gen_tokens,
            "ttft_ms_p50": round(med_ttft, 1),
            "ttft_ms_p95": round(pct(ttft, 0.95), 1),
            "prefill_tok_s": round(n_prompt / (med_ttft / 1000), 1),
            "decode_tok_s_p50": round(statistics.median(decode), 2),
            "decode_tok_s_min": round(min(decode), 2),
            "runs": runs,
        })

    return {
        "model_file": os.path.basename(model_path),
        "model_size_gb": round(os.path.getsize(model_path) / 1e9, 2),
        "load_s": round(load_s, 1),
        "peak_rss_mb": round(peak_rss_mb(), 0),
        "n_threads": llm.n_threads,
        "env": environment(llm.n_threads),
        "results": results,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-tokens", type=int, nargs="+", default=[128, 512])
    ap.add_argument("--gen-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = bench(a.model, a.prompt_tokens, a.gen_tokens, a.runs, a.warmup, a.threads)
    print(json.dumps(r, indent=2))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(r, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
