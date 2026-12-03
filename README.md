# EDGE-AGENT
On-device LLM agent: grammar-constrained tool calling with Llama 3.2 3B via llama.cpp.

## TL;DR
A tool-calling agent that runs entirely on CPU. Every tool call it emits is
grammar-checked JSON with schema-valid arguments, and it never invents a tool.
On a 120-prompt eval with Llama 3.2 3B Q4_K_M it picks the right action and
arguments **60.8% of the time (95% CI 51.9–69.1%)**, with **100% valid JSON**
and **0 hallucinated tools**. The error analysis below says where the other 39% goes.

## Architecture
```
user ─► Agent loop ─► llama.cpp (Llama 3.2 3B, GGUF) ─► one model step
            ▲                       │  constrained by a GBNF grammar compiled
            │                       ▼  from the tool specs
            │              tool call JSON ──► ToolRegistry ──► validated args ──► tool
            └──── tool result (role "tool") ◄─────────────────────────────────────┘
                  ... until the model answers in prose, or the step budget runs out
```
- **Prompt** (`agent/loop.py`): a system prompt with the call format, when to use
  tools (company facts come from `search_docs`, live data from the matching tool),
  and the tool list generated from the specs.
- **Grammar** (`model/grammar.py`): each step's output must be **prose with no `{`**,
  **a typed tool call**, or **a short lead-in sentence followed by a tool call**.
  Calls are typed per tool: only real tool names, required arguments first,
  enum values only, correct JSON types. `sql_query` strings can't end on an
  operator.
- **Tools** (`tools/`): `search_docs` (BM25 over 16 policy docs), `sql_query`
  (read-only SQLite), `calculator`, `file_io` (sandboxed), `get_weather`,
  `convert_units`.
- **Loop guards**: retries for invalid calls, a step budget, and a guard against
  repeating the same call. After either limit the model must answer in prose.
- **Interfaces**: CLI (`edge-agent`), FastAPI + WebSocket server, eval harness,
  speed benchmark.

## Results
Llama 3.2 3B Instruct **Q4_K_M**, grammar on. 120 prompts in 6 categories.
Measured on a Kaggle CPU (Intel Xeon @ 2.20 GHz, 2 physical cores, 31 GB RAM),
**not** an edge device.

| Metric | Value |
|---|---|
| Task accuracy (right tool + right args, or correctly no tool) | **60.8%** (95% CI 51.9–69.1, 73/120) |
| Tool-selection accuracy | 65.8% (57.0–73.7) |
| Argument accuracy (tool items) | 54.4% (44.2–64.3, 49/90) |
| Valid-JSON rate of emitted calls | **100%** (72/72) |
| Schema-valid calls | 98.6% (71/72) |
| Hallucinated tool calls | **0** |
| Correctly answers without a tool (no-tool recall) | 80.0% (24/30) |
| Eval latency per item | p50 5.5 s, p95 11.7 s |

| Category | n | Task accuracy |
|---|---|---|
| unsupported request (should decline) | 5 | 100% |
| no tool needed (chat / general knowledge) | 20 | 90% |
| multi-step | 10 | 70% |
| simple | 60 | 60% |
| paraphrase | 20 | 30% |
| missing required argument (should ask) | 5 | 20% |

**Speed** (`benchmarks/speed.py`, same Kaggle CPU, 2 threads, Q4_K_M):

| Prompt tokens | TTFT p50 | Prefill | Decode | Peak RSS | Load |
|---|---|---|---|---|---|
| 128 | 6.5 s | 19.6 tok/s | 6.2 tok/s | 3.5 GB | 2.7 s |
| 512 | 27.2 s | 18.8 tok/s | 5.9 tok/s | | |

Shared cloud CPUs are slow. These numbers are a floor, not on-device figures.

**Not yet measured (TODO):** Q8_0 and F16 quantizations, the no-grammar
baseline (`--no-grammar`), and speed on a real edge device.

## What we learned (error analysis)
| Finding | Evidence | Fix | Result |
|---|---|---|---|
| A grammar of the form "tool call OR brace-free prose" blocked real calls | The model wrote "I'll use the calculator: `"calculator": "0.17*2340"`". Its first word committed it to prose, `{` was banned, and it produced a fake call | Allow a brace-free lead-in followed by a typed call | The calculator call runs |
| The model didn't know company facts live in the knowledge base | It replied "Which department are you in?" to policy questions | State the deployment context in the system prompt | Knowledge-base misses 10/10 → about 5/10 |
| The model **repeats phrases the prompt says to avoid** | After the prompt listed unwanted replies, 9/10 weather answers said "which team are you in… check the knowledge base" | Positive-only instructions | Task accuracy 47.5% → 60.8% |
| SQL values in double quotes end the JSON string | `WHERE city = "` and then the call closes, **with or without a grammar** | `sql` string type that can't end on an operator | SQL argument errors 13 → 6 |
| A one-word routing step (tool name or "none") before each reply | Fixed knowledge-base misses, but the model called a tool on chat (no-tool 90% → 35%) | Kept as opt-in (`--router`) | Task accuracy 50.0% → 44.2% at the time, so it's off by default |

Remaining failures (v5): **missed tool calls 24** (weather 8, search_docs 8,
file_io 5, calculator 3), wrong tool 11 (unit conversions sent to
`calculator`), unnecessary tool calls 6, wrong arguments 6.

## Run
```bash
pip install -e ".[server,dev]"
bash scripts/download_models.sh                    # GGUFs into models/
cp .env.example .env
pytest -q                                          # no model needed
edge-agent                                         # interactive chat
uvicorn edge_agent.server.app:app --port 8000      # HTTP + WebSocket
python -m eval.harness --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --out eval_results.json
python benchmarks/speed.py --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --threads 4
```
Flags: `--no-grammar` (baseline), `--format legacy|native`, `--few-shot`,
`--router off|generate|prob` with `--router-threshold`, `--lora adapter.gguf`,
`--split dev|test`, `--limit N`, `--category NAME`.

## Evaluation protocol
- **dev** (`eval/dataset.jsonl`, 120 items): the prompt and tools were iterated
  against it, so its scores are optimistic. Use it for tuning.
- **test** (`eval/test.jsonl`, 120 held-out items, same category mix): never
  tune against it. Run each configuration you report on it once.
- `tests/test_dataset.py` checks that every expected call executes, that the
  splits share no prompt, and that no prompt example or training example
  duplicates or closely resembles an eval prompt.

## Experiments (structural changes)
Each change is behind a flag, so it can be measured against the baseline on
the same split. Run on `--split test` and fill in the table.

| Config | Flags | Test task acc. |
|---|---|---|
| Baseline | (none) | TODO |
| Native Llama format | `--format native` | TODO |
| + worked examples | `--format native --few-shot` | TODO |
| + probability router | `--format native --router prob --router-threshold 0.9` | TODO |
| LoRA fine-tune | `--format native --lora train/out/adapter.gguf` (see `train/README.md`) | TODO |
| 8B reference | `--model models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (`EDGE_DOWNLOAD_8B=1 bash scripts/download_models.sh`) | TODO |

- **Native format:** calls are written as `{"name", "parameters"}`, the tool
  definitions go in the first user turn as JSON schemas, and tool results use
  the `ipython` role, matching Meta's Llama 3.2 tool-calling format.
- **Probability router:** on the first step of a turn it scores "which tool, or
  none" from next-token probabilities (one forward pass, no sampling). It forces
  that tool only when the probability is at or above the threshold; otherwise the
  model decides as usual, so it can add calls but never remove them. Each item's
  router probabilities are saved in the results JSON, so you can pick the
  threshold on dev.
- **Tool changes (always on):**
  - `sql_query` takes `?` placeholders plus a `params` list, so values are no
    longer quoted inside the JSON string.
  - The `calculator` and `convert_units` descriptions now direct unit questions
    to `convert_units`.
- **Quick check before a long run:**
  `python scripts/smoke_structured.py --model <gguf> [--lora <adapter.gguf>]`.

**Low on RAM?** The 3B Q4_K_M model needs about 3.5 GB. It runs on a free Kaggle
CPU notebook (Internet on, accelerator None). Clone the repo, run
`pip install llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`,
then `pip install -e ".[server,dev]"`, and download the GGUF with `huggingface_hub`.

## Built with Llama
This project uses Llama 3.2, licensed under the Llama 3.2 Community License.
Built with Llama.
