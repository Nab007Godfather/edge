import time, json, statistics, argparse, os, psutil
from edge_agent.model.llm import LLM

PROMPT = "Explain the trade-offs of quantizing an LLM to Q4_K_M vs Q8_0. " * 8  # ~256 tok
N_WARMUP, N_RUNS = 3, 20

def bench(model_path: str, n_threads: int | None = None) -> dict:
    llm = LLM(model_path, n_threads=n_threads)
    msgs = [{"role": "user", "content": PROMPT}]
    proc = psutil.Process(os.getpid())

    ttfts, tps = [], []
    for i in range(N_WARMUP + N_RUNS):
        t0 = time.perf_counter()
        first = None
        n_tok = 0
        for tok in llm.stream_chat(msgs, max_tokens=128):
            if first is None:
                first = time.perf_counter()
            n_tok += 1
        t1 = time.perf_counter()
        if i < N_WARMUP: continue
        ttfts.append((first - t0) * 1000)
        tps.append(n_tok / (t1 - first) if first else 0.0)

    def p(v, q): 
        v = sorted(v); return v[min(len(v)-1, int(q*len(v)))]
    return {
        "model": model_path, "n_threads": n_threads or os.cpu_count(),
        "ttft_ms_median": statistics.median(ttfts),
        "ttft_ms_p95": p(ttfts, 0.95),
        "tok_per_s_median": statistics.median(tps),
        "peak_rss_mb": proc.memory_info().rss / 1e6,
        "n_runs": N_RUNS,
    }

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    r = bench(a.model, a.threads)
    print(json.dumps(r, indent=2))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=2)
