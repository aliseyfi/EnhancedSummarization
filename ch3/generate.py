"""Phase 4: summarization with both summarizers, including the two-turn
DOC-PLAN condition (Section 3.5.1, prompts A.4-A.5)."""
from __future__ import annotations

from pathlib import Path

from . import config as C
from . import prompts as P
from .llm import LLM


class LlamaGenerator:
    """Batched greedy generation with Llama-3.1-8B-Instruct + one LoRA adapter."""

    def __init__(self, adapter: Path | None, batch_size: int = 16):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        from .data import llama_tokenizer
        self.tok = llama_tokenizer()
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        base = AutoModelForCausalLM.from_pretrained(C.LLAMA, torch_dtype=torch.bfloat16,
                                                    device_map="cuda")
        self.model = (PeftModel.from_pretrained(base, str(adapter)) if adapter else base).eval()
        self.bs = batch_size

    def generate(self, prompts: list[str]) -> list[str]:
        import torch
        out = []
        for i in range(0, len(prompts), self.bs):
            chats = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                                                  add_generation_prompt=True, tokenize=False)
                     for p in prompts[i:i + self.bs]]
            enc = self.tok(chats, return_tensors="pt", padding=True,
                           add_special_tokens=False).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, **C.LLAMA_DECODING,
                                          pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            out += [t.strip() for t in self.tok.batch_decode(new, skip_special_tokens=True)]
        return out

    def close(self):
        import torch
        del self.model
        torch.cuda.empty_cache()


class GptGenerator:
    """GPT-6.1 Sol, prompted. Runs differ only in decoding seed (B.6)."""

    def __init__(self, seed: int):
        self.llm, self.seed, self.dec = LLM(C.GPT), seed, C.GptDecoding()

    def generate(self, prompts: list[str]) -> list[str]:
        return [self.llm.ask(p, temperature=self.dec.temperature, top_p=self.dec.top_p,
                             max_tokens=self.dec.max_tokens, seed=self.seed)
                for p in prompts]


def doc_plan(gen, articles: list[str]) -> tuple[list[str], list[str]]:
    """Two calls per article: plan (at most five events), then summary from
    the article and that list. For Llama, `gen` carries the DOC adapter of
    the same seed. [mine: the chapter did not record which DOC seed was used
    for each DOC-PLAN run; here run k uses DOC seed k]"""
    plans = gen.generate([P.PLAN_TURN1.format(article=a) for a in articles])
    summ = gen.generate([P.PLAN_TURN2.format(article=a, plan=p)
                         for a, p in zip(articles, plans)])
    return plans, summ
