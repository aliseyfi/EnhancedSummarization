"""Descriptive automatic metrics (Section 3.5.2, Appendix B.6)."""
from __future__ import annotations

import math


def rouge(hyps: list[str], refs: list[str]) -> list[dict]:
    """Google Research rouge_score with stemming; ROUGE-L is the
    sentence-level variant (rougeL), as in the chapter - not rougeLsum."""
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    return [{k: v.fmeasure * 100 for k, v in sc.score(r, h).items()}
            for h, r in zip(hyps, refs)]


def bertscore(hyps: list[str], refs: list[str], train_refs: list[str]) -> list[float]:
    """roberta-large, IDF from the training split, not rescaled (B.6). The
    chapter does not say whether IDF came from training articles or training
    summaries; I use the training reference summaries. [mine]"""
    from bert_score import BERTScorer
    sc = BERTScorer(model_type="roberta-large", idf=True, idf_sents=train_refs,
                    rescale_with_baseline=False, lang="en")
    _, _, f = sc.score(hyps, refs)
    return [x * 100 for x in f.tolist()]


def alignscore(hyps: list[str], articles: list[str], ckpt: str) -> list[float]:
    """AlignScore-large, nli_sp mode, article as context."""
    from alignscore import AlignScore
    sc = AlignScore(model="roberta-large", batch_size=16, device="cuda:0",
                    ckpt_path=ckpt, evaluation_mode="nli_sp")
    return sc.score(contexts=articles, claims=hyps)


def qafacteval(hyps: list[str], articles: list[str], model_folder: str) -> list[float]:
    """QAFactEval with the authors' default configuration (LERC-QuIP)."""
    from qafacteval import QAFactEval
    kw = dict(cuda_device=0, use_lerc_quip=True, verbose=False, generation_batch_size=32,
              answering_batch_size=32, lerc_batch_size=8)
    m = QAFactEval(lerc_quip_path=f"{model_folder}/quip-512-mocha",
                   generation_model_path=f"{model_folder}/generation/model.tar.gz",
                   answering_model_dir=f"{model_folder}/answering",
                   lerc_model_path=f"{model_folder}/lerc/model.tar.gz",
                   lerc_pretrained_model_path=f"{model_folder}/lerc/pretraining.tar.gz",
                   **kw)
    res = m.score_batch_qafacteval(articles, [[h] for h in hyps], return_qa_pairs=False)
    return [r[0]["qa-eval"]["lerc_quip"] for r in res]


def aggregate_recall(per_article: list[tuple[int, int]]) -> dict[str, float]:
    """Gold event recall both ways, from (covered, total) per article:
    macro = mean of per-article recall; micro = pooled over all gold events
    (as Chapter 2 scores the pipeline). The chapter leaves this open."""
    valid = [(c, t) for c, t in per_article if t > 0]
    macro = sum(c / t for c, t in valid) / len(valid) if valid else math.nan
    tot = sum(t for _, t in valid)
    micro = sum(c for c, _ in valid) / tot if tot else math.nan
    return {"macro": macro, "micro": micro}


def mean_sd(values: list[float]) -> tuple[float, float]:
    n = len(values)
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return m, sd
