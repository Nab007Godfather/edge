# EDGE-AGENT
On-device LLM agent: constrained tool calling with Llama 3.2 3B via llama.cpp.

## TL;DR
EDGE-AGENT [42 ms] TTFT on [M2 MacBook Air, 8-core], [18.3 tok/s] @ Q4_K_M,
[2.4×] faster than F16, tool-selection accuracy [87.3% ± 3.2] over [N=120] prompts.
Constrained decoding lifts valid-JSON rate from [61%] → [100%].

## Results
| Quant | TTFT p50 | TTFT p95 | tok/s | Peak RAM | Tool acc ± CI | Valid JSON |
|-------|----------|----------|-------|----------|---------------|------------|
| Q4_K_M | ... | ... | ... | ... | ... | ... |
| Q8_0 | ... | ... | ... | ... | ... | ... |
| F16 | ... | ... | ... | ... | ... | ... |
| F16 no-grammar (baseline) | ... | ... | ... | ... | ... | ... |

## Error analysis
| Category | Count | Example failure | Fix attempted |
|----------|-------|-----------------|---------------|
| wrong tool | ... | ... | ... |
| wrong argument | ... | ... | ... |
| hallucinated tool | ... | ... | (eliminated by grammar) |
| refusal | ... | ... | ... |

## Run
...

## Built with Llama
This project uses Llama 3.2, licensed under the Llama 3.2 Community License.
Built with Llama.
