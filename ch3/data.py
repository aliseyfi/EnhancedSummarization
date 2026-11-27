"""Data loading, the fixed samples, article truncation and sentence splitting."""
from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path

from . import config as C


# ---------------------------------------------------------------- JSONL helpers
def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- tokenizers
@lru_cache(maxsize=None)
def llama_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(C.LLAMA)


@lru_cache(maxsize=None)
def gpt_encoding():
    # The chapter counts the block cap "with each summarizer's own tokenizer".
    # tiktoken has no public entry for gpt-6.1-sol; o200k_base is the closest
    # published encoding. [mine - check against the original code]
    import tiktoken
    try:
        return tiktoken.encoding_for_model(C.GPT)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str, summarizer: str) -> int:
    if summarizer == "llama":
        return len(llama_tokenizer()(text, add_special_tokens=False)["input_ids"])
    if summarizer == "gpt":
        return len(gpt_encoding().encode(text))
    raise ValueError(summarizer)


def truncate_article(text: str, max_tokens: int = C.ARTICLE_MAX_TOKENS) -> str:
    """Cut the article to its first `max_tokens` Llama-3.1 tokens, at a
    character offset, so the kept text is an exact prefix of the original
    (event spans then index both the truncated and the full article)."""
    enc = llama_tokenizer()(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if len(offsets) <= max_tokens:
        return text
    return text[: offsets[max_tokens - 1][1]]


# ---------------------------------------------------------------- spaCy
@lru_cache(maxsize=None)
def nlp():
    import spacy
    return spacy.load("en_core_web_sm")   # [mine] parser for sentences + lemmas


def sentences(text: str) -> list[dict]:
    """Sentence segmentation with character offsets. The detector's
    `sentence_id` is not trusted; we recompute it from the span."""
    doc = nlp()(text)
    return [{"id": i, "start": s.start_char, "end": s.end_char, "text": s.text}
            for i, s in enumerate(doc.sents)]


def sentence_of(span: tuple[int, int], sents: list[dict]) -> int | None:
    for s in sents:
        if s["start"] <= span[0] < s["end"]:
            return s["id"]
    return None


# ---------------------------------------------------------------- samples
def build_splits(out_dir: Path = C.DATA_DIR) -> dict[str, list[dict]]:
    """Draw the 5,000 / 500 / 1,000 samples with a fixed seed and the first
    a seeded random 100 of the test articles as the gold subset (the chapter
    does not say how the 100 were chosen). Writes data/{split}.jsonl."""
    from datasets import load_dataset

    ds = load_dataset(*C.DATASET)
    rng = random.Random(C.SPLIT_SEED)
    plan = {"train": ("train", C.N_TRAIN), "val": ("validation", C.N_VAL),
            "test": ("test", C.N_TEST)}
    out = {}
    for name, (hf_split, n) in plan.items():
        idx = sorted(rng.sample(range(len(ds[hf_split])), n))
        rows = []
        for i in idx:
            ex = ds[hf_split][i]
            art = truncate_article(ex["article"])
            rows.append({"id": ex["id"], "split": name, "article": art,
                         "reference": ex["highlights"],
                         "truncated": len(art) < len(ex["article"])})
        write_jsonl(out_dir / f"{name}.jsonl", rows)
        out[name] = rows
    # Gold subset: chosen by seed, not "first 100", so it is a random sample.
    gold_ids = sorted(r["id"] for r in rng.sample(out["test"], C.N_GOLD))
    (out_dir / "gold_ids.json").write_text(json.dumps(gold_ids))
    return out
