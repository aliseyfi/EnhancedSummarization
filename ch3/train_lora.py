"""LoRA fine-tuning of Llama-3.1-8B-Instruct, one adapter per condition and
seed (Section 3.5.1, Appendix B.6).

Each adapter adds dW = B A (rank r) to the frozen W0 of q_proj and v_proj and
is trained with the next-token loss on the reference summary y only:

    L = - sum_t log p(y_t | x, y_<t ; W0 + (alpha / r) B A)

Model selection: a checkpoint is saved at the end of every epoch, each is
scored on the 500 validation articles by ROUGE-L, and the best is kept.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import config as C
from .data import llama_tokenizer

LC = C.LoraConfig()


def chat_ids(prompt: str, target: str | None = None):
    """Token ids for the chat-formatted prompt, and (when training) the
    labels with every prompt token masked to -100."""
    tok = llama_tokenizer()
    msgs = [{"role": "user", "content": prompt}]
    p_ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    if target is None:
        return p_ids
    y_ids = tok(target + tok.eos_token, add_special_tokens=False)["input_ids"]
    return p_ids + y_ids, [-100] * len(p_ids) + y_ids


class SFTDataset:
    def __init__(self, examples: list[dict]):
        self.items = [chat_ids(e["prompt"], e["reference"]) for e in examples]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id: int):
    import torch
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    lab = torch.full((len(batch), n), -100)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):          # right padding for training
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"])
        lab[i, :L] = torch.tensor(b["labels"])
        att[i, :L] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def train(condition: str, seed: int, train_ex: list[dict], val_ex: list[dict],
          out_dir: Path) -> Path:
    """Train one adapter; return the directory of the selected checkpoint.
    `train_ex` / `val_ex`: dicts with 'prompt' (built by blocks.build_inputs
    for this condition) and 'reference'."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, Trainer, TrainingArguments,
                              set_seed)

    from .generate import LlamaGenerator
    from .metrics import rouge

    set_seed(seed)
    tok = llama_tokenizer()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(C.LLAMA, torch_dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(
        r=LC.r, lora_alpha=LC.alpha, lora_dropout=LC.dropout,
        target_modules=list(LC.target_modules), task_type="CAUSAL_LM"))

    run_dir = out_dir / f"{condition}_seed{seed}"
    args = TrainingArguments(
        output_dir=str(run_dir / "ckpt"), num_train_epochs=LC.epochs,
        learning_rate=LC.lr, per_device_train_batch_size=LC.per_device_batch,
        gradient_accumulation_steps=LC.grad_accum, warmup_ratio=LC.warmup_ratio,
        lr_scheduler_type="cosine", bf16=LC.bf16, logging_steps=25,
        save_strategy="epoch", save_total_limit=LC.epochs, seed=seed,
        data_seed=seed, report_to=[], remove_unused_columns=False)
    Trainer(model=model, args=args, train_dataset=SFTDataset(train_ex),
            data_collator=lambda b: collate(b, pad_id)).train()
    del model
    torch.cuda.empty_cache()

    # --- select the epoch checkpoint with the best validation ROUGE-L
    scores = {}
    refs = [e["reference"] for e in val_ex]
    for ck in sorted((run_dir / "ckpt").glob("checkpoint-*"),
                     key=lambda p: int(p.name.split("-")[1])):
        gen = LlamaGenerator(adapter=ck)
        hyps = gen.generate([e["prompt"] for e in val_ex])
        scores[ck.name] = sum(r["rougeL"] for r in rouge(hyps, refs)) / len(refs)
        gen.close()
    best = max(scores, key=scores.get)
    final = run_dir / "adapter"
    if final.exists():
        shutil.rmtree(final)
    shutil.copytree(run_dir / "ckpt" / best, final)
    (run_dir / "selection.json").write_text(json.dumps(
        {"val_rougeL": scores, "selected": best}, indent=2))
    return final
