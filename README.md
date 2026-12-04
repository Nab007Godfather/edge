# EDGE-AGENT
On-device LLM agent: grammar-constrained tool calling with Llama 3.2 3B via llama.cpp.

## TL;DR
A tool-calling agent that runs entirely on CPU. Every tool call it emits is
grammar-checked JSON with schema-valid arguments, and it never invents a tool.
On a **held-out** 120-prompt test set with Llama 3.2 3B Q4_K_M it picks the
right action and arguments **94.2% of the time (95% CI 88.4–97.1%)** with a
LoRA adapter (83.3% with prompt examples alone, 65.8% baseline), with **100%
valid JSON** and **0 hallucinated tools**. The error analysis below says where
the rest goes.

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
Llama 3.2 3B Instruct **Q4_K_M**, grammar on, legacy call format, `--few-shot`
(the 8-example set). **Held-out test split**, 120 prompts in 6 categories.
Measured on a Kaggle CPU (Intel Xeon @ 2.20 GHz, 2 physical cores, 31 GB RAM),
**not** an edge device.

| Metric | Value |
|---|---|
| Task accuracy (right tool + right args, or correctly no tool) | **83.3%** (95% CI 75.7–88.9, 100/120) |
| Tool-selection accuracy | 87.5% (80.4–92.3) |
| Argument accuracy (tool items) | 86.7% (78.1–92.2, 78/90) |
| Valid-JSON rate of emitted calls | **100%** (95/95) |
| Schema-valid calls | 98.9% (94/95) |
| Hallucinated tool calls | **0** |
| Correctly answers without a tool (no-tool recall) | 73.3% (22/30) |
| Eval latency per item | p50 5.4 s, p95 9.5 s |

| Category | n | Task accuracy (no examples → with examples) |
|---|---|---|
| multi-step | 10 | 80% → 90% |
| simple | 60 | 65% → 90% |
| no tool needed (chat / general knowledge) | 20 | 95% → 85% |
| unsupported request (should decline) | 5 | 80% → 80% |
| paraphrase | 20 | 35% → 75% |
| missing required argument (should ask) | 5 | 40% → 20% |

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

| Worked examples in the system prompt (`--few-shot`) | Missed tool calls were the top failure (23 on test) | 8 short examples, one per tool plus a direct answer and a clarifying question | Test task accuracy 65.8% → 83.3%; missed calls 23 → 3 |
| Examples are copied into **missing** arguments | "Convert this to miles." → `3 oz` and "Read the file." → `ideas.txt`, the exact values from the examples | Tried a rebalanced set: 6 calls, 5 non-calls (adds a decline and a second clarifying example) | Dev 83.3% → 82.5%: asking for missing info 20% → 40% and declines 60% → 80%, but argument errors 5 → 8. No net gain, so it was reverted |

Remaining failures (test, `--few-shot`): **unnecessary tool calls 8** (4 of 5
missing-argument prompts), wrong arguments 5 (SQL value casing and plurals such
as `'Shipped'` and `'Sensor Kits'`, or a missing `WHERE`), wrong tool 4, missed calls 3.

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
the same split. Configurations were compared on dev; only the ones worth
reporting were run on test, once each.

| Config | Flags | Dev task acc. | Test task acc. | No-tool recall (dev) | p50 (dev) |
|---|---|---|---|---|---|
| Baseline | (none) | 70.8% | 65.8% (57.0–73.7) | 86.7% | 6.5 s |
| **Worked examples** | `--few-shot` | **83.3%** | **83.3% (75.7–88.9)** | 66.7% | 5.3 s |
| Native Llama format + examples | `--format native --few-shot` | 78.3% | not run | 56.7% | 5.7 s |
| Examples + probability router | `--few-shot --router prob --router-threshold 0.9` | 80.8% | not run | 56.7% | 10.3 s |
| Rebalanced examples (11, reverted) | `--few-shot` | 82.5% | not run | 73.3% | 5.8 s |
| **LoRA fine-tune** | `--lora train/out/adapter.gguf` (see `train/README.md`) | **95.0%** | **94.2% (88.4–97.1)** | 96.7% | 5.1 s |
| 8B reference | `--model models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` (`EDGE_DOWNLOAD_8B=1 bash scripts/download_models.sh`) | TODO | TODO | TODO | TODO |

- **Dev and test agree** for worked examples (83.3% on both) and for LoRA
  (95.0% / 94.2%), so neither gain is an artifact of tuning on dev.
- **LoRA** (legacy format, no prompt examples) fixed the trade-off that prompt
  changes could only shift: on test, missed calls 3 → 0, asking for missing
  arguments 20% → 100%, declining unsupported requests 80% → 100%, no-tool
  recall 73.3% → 96.7%. Remaining errors: 5 wrong arguments, 1 wrong tool,
  1 unnecessary call.
- **LoRA training:** `unsloth/Llama-3.2-3B-Instruct` (fp16), rank 16 on all
  attention and MLP projections, 2 epochs, lr 2e-4, 1,594 generated examples
  (tool calls, direct answers, clarifying questions, declines; general answers
  self-distilled from the base model), one Kaggle T4. The adapter is about 50 MB
  and is applied at load time to the same Q4_K_M GGUF, with no merge or
  re-quantization.
- **Scope of the LoRA result:** the training data uses the same tools, database
  and documents as the eval (no shared or near-duplicate prompts; see
  `tests/test_dataset.py`), so it measures a domain-specific adapter. Accuracy on
  new tools or a different schema is not measured.
- **Native format and the router lost on dev.** Both made the model call tools
  more often when it shouldn't (no-tool recall 56.7%); the router also doubled
  latency (an extra scoring pass over the prompt each turn).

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
