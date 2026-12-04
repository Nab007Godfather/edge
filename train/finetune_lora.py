"""LoRA fine-tune Llama 3.2 3B Instruct for the agent's tool-calling decisions.

Runs on a free Kaggle GPU (T4/P100, 16 GB). See train/README.md for the full
notebook recipe, including converting the adapter to GGUF for llama.cpp.

    python -m train.make_sft_data --format native --out train/out/sft.jsonl
    python -m train.finetune_lora --data train/out/sft.jsonl --format native --out train/out/adapter

Steps:
1. Self-distillation: rows with target null (general questions) get the BASE
   model's own short answer, so training teaches when to call tools without
   changing how the model chats. Answers containing "{" are dropped (the
   agent's grammar never lets prose contain "{").
2. Prompts are rendered exactly as the agent renders them (Agent._messages:
   same system prompt, tool definitions and call format) through the model's
   chat template; only the assistant reply is trained (prompt tokens masked).
3. LoRA (r=16 on attention + MLP projections), fp16 base, fp32 adapter weights.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

from edge_agent.agent.loop import Agent
from edge_agent.tools.builtin import build_registry

DISTILL_SYSTEM = "You are a helpful assistant. Answer briefly, in at most three sentences."


def load_rows(path: str, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    return rows[:limit] if limit else rows


def distill(model, tok, rows: list[dict], batch: int = 8, max_new: int = 120) -> list[dict]:
    import torch

    todo = [r for r in rows if r["target"] is None]
    distilled = {id(r) for r in todo}
    print(f"self-distilling {len(todo)} answers from the base model ...", flush=True)
    tok.padding_side = "left"
    model.eval()
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        prompts = [tok.apply_chat_template(
            [{"role": "system", "content": DISTILL_SYSTEM},
             {"role": "user", "content": r["history"][-1]["content"]}],
            tokenize=False, add_generation_prompt=True) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for r, seq in zip(chunk, out):
            r["target"] = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    tok.padding_side = "right"
    # Only distilled answers are filtered: prose may never contain "{" (the grammar
    # forbids it), but tool-call targets are JSON and must be kept.
    kept = [r for r in rows
            if r["target"] and not (id(r) in distilled and "{" in r["target"])]
    print(f"kept {len(kept)}/{len(rows)} rows after distillation", flush=True)
    return kept


def encode(rows: list[dict], agent: Agent, tok, max_len: int) -> list[dict]:
    """Token ids with labels masked to the assistant reply only."""
    eot = "<|eot_id|>"
    out, skipped = [], 0
    for r in rows:
        prompt = tok.apply_chat_template(agent._messages(r["history"]), tokenize=False,
                                         add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(prompt + r["target"] + eot, add_special_tokens=False)["input_ids"]
        if len(f_ids) > max_len or f_ids[:len(p_ids)] != p_ids:
            skipped += 1
            continue
        out.append({"input_ids": f_ids, "attention_mask": [1] * len(f_ids),
                    "labels": [-100] * len(p_ids) + f_ids[len(p_ids):]})
    lengths = sorted(len(x["input_ids"]) for x in out)
    print(f"encoded {len(out)} examples (skipped {skipped}); tokens p50={lengths[len(lengths)//2]} "
          f"max={lengths[-1]}", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="train/out/sft.jsonl")
    ap.add_argument("--base", default="unsloth/Llama-3.2-3B-Instruct",
                    help="HF model id (ungated copy of meta-llama/Llama-3.2-3B-Instruct)")
    ap.add_argument("--format", dest="call_format", choices=["legacy", "native"], default="legacy")
    ap.add_argument("--few-shot", action="store_true",
                    help="train with the few-shot prompt (then evaluate with --few-shot too)")
    ap.add_argument("--out", default="train/out/adapter")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N rows (smoke test)")
    a = ap.parse_args(argv)

    # One GPU only: on a 2-GPU machine (Kaggle T4 x2) Trainer wraps the model in
    # DataParallel, which replicates it and reduces gradients onto GPU 0 -> OOM.
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Trainer, TrainingArguments)

    tok = AutoTokenizer.from_pretrained(a.base)
    pad = "<|finetune_right_pad_id|>"
    tok.pad_token = pad if pad in tok.get_vocab() else tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.base, torch_dtype=torch.float16,
                                                 device_map={"": 0})

    rows = distill(model, tok, load_rows(a.data, a.limit))
    with tempfile.TemporaryDirectory() as tmp:
        agent = Agent(llm=None, registry=build_registry(Path(tmp) / "ws"),  # prompt building only
                      call_format=a.call_format, few_shot=a.few_shot)
        data = encode(rows, agent, tok, a.max_len)

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():   # fp16 AMP needs fp32 trainable weights
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    out = Path(a.out)
    # warmup_ratio was removed in transformers 5; warmup_steps works everywhere
    total_steps = math.ceil(len(data) / (a.batch * a.grad_accum) * a.epochs)
    trainer = Trainer(
        model=model,
        train_dataset=Dataset.from_list(data),
        data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
        args=TrainingArguments(
            output_dir=str(out / "checkpoints"), per_device_train_batch_size=a.batch,
            gradient_accumulation_steps=a.grad_accum, num_train_epochs=a.epochs,
            learning_rate=a.lr, lr_scheduler_type="cosine",
            warmup_steps=max(1, round(0.03 * total_steps)),
            logging_steps=10, save_strategy="no", fp16=True, report_to="none",
            remove_unused_columns=False),
    )
    trainer.train()
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "edge_agent_train.json").write_text(json.dumps({
        "base": a.base, "call_format": a.call_format, "few_shot": a.few_shot,
        "examples": len(data), "epochs": a.epochs, "lr": a.lr, "rank": a.rank}, indent=2))
    print(f"saved adapter to {out}. Evaluate with --format {a.call_format}"
          f"{' --few-shot' if a.few_shot else ''} --lora <adapter.gguf>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
