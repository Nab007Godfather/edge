# Fine-tuning a LoRA adapter (free Kaggle GPU)

The adapter teaches Llama 3.2 3B **when** to call which tool, in the agent's own
prompt format. It is trained on generated examples (`make_sft_data.py`) that
share no prompt, and no near-duplicate prompt, with the dev or test eval sets
(checked in `tests/test_dataset.py`). The test split stays a fair measure.

Base model: `unsloth/Llama-3.2-3B-Instruct`, an ungated copy of Meta's weights
(Llama 3.2 Community License). The adapter is converted to GGUF and applied on
top of the same Q4_K_M model the agent already uses, so there's no merge and
no re-quantization.

## Kaggle notebook
New notebook → **Accelerator: GPU T4 x2** (or P100) → **Internet: On**. Add your
`GITHUB_TOKEN` secret as before.

**1. Code and dependencies**
```python
import os, subprocess
from kaggle_secrets import UserSecretsClient
os.chdir("/kaggle/working")
t = UserSecretsClient().get_secret("GITHUB_TOKEN")
subprocess.run(["git", "clone", "-q", "-b", "structured-improvements",
                f"https://{t}@github.com/Nab007Godfather/edge.git"], check=True)
os.chdir("/kaggle/working/edge")
!pip install -q -e . peft datasets
!pip uninstall -y -q torchao   # Kaggle ships torchao 0.10, which recent peft rejects; it is not needed
```

**2. Data** (about 1,600 examples, a few seconds)
```python
!python -m train.make_sft_data --format legacy --out train/out/sft.jsonl
```

**3. Train** (about 1–2 h on a T4 for 2 epochs; try `--limit 64 --epochs 0.1` first)
```python
!python -m train.finetune_lora --data train/out/sft.jsonl --format legacy --out train/out/adapter
```

**4. Convert the adapter to GGUF**
```python
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/working/llama.cpp
!pip install -q gguf
from huggingface_hub import snapshot_download
base = snapshot_download("unsloth/Llama-3.2-3B-Instruct", allow_patterns=["*.json"])
!python /kaggle/working/llama.cpp/convert_lora_to_gguf.py train/out/adapter --base {base} --outfile train/out/adapter.gguf --outtype f16
```
Download `train/out/adapter.gguf` (about 50 MB) from the Output panel, or keep the session open.

**5. Evaluate on CPU with llama.cpp** (same setup as the other eval runs)
```python
!pip install -q llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
from huggingface_hub import hf_hub_download
hf_hub_download("bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf", local_dir="models")
!python scripts/smoke_structured.py --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --lora train/out/adapter.gguf
!python -m eval.harness --model models/Llama-3.2-3B-Instruct-Q4_K_M.gguf --lora train/out/adapter.gguf --format legacy --split test --out /kaggle/working/eval_test_lora.json
```
Always evaluate with the same `--format` (and `--few-shot`, if you trained with it)
that the adapter was trained with. `train/out/adapter/edge_agent_train.json` records them.

## Notes
- **General questions:** for those, the trainer uses the base model's own answers
  (self-distillation), so the adapter learns the tool-or-no-tool decision rather
  than a new chat style.
- **Leakage:** changing templates in `make_sft_data.py` is fine, but keep the leakage
  tests passing. Never add eval prompts to the training data.
