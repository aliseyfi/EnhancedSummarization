"""End-to-end driver. Each stage reads the previous stage's JSONL from data/
or runs/ and writes its own, so stages can be re-run independently.

    python -m ch3.run splits
    python -m ch3.run events   --split {train,val,test}
    python -m ch3.run blocks   --split {train,val,test}
    python -m ch3.run train    --condition EVT-AMR --seed 0
    python -m ch3.run generate --summarizer {llama,gpt} --condition EVT-AMR --seed 0
    python -m ch3.run judge    --summarizer {llama,gpt} [--second]
    python -m ch3.run metrics  --summarizer {llama,gpt}
    python -m ch3.run report
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from . import config as C
from .data import build_splits, read_jsonl, write_jsonl


def _rows(split):
    return read_jsonl(C.DATA_DIR / f"{split}.jsonl")


def _pmap(fn, items, workers=16):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


# ---------------------------------------------------------------- stages
def stage_events(split: str):
    from .events import run_event_pipeline
    from .llm import LLM
    llm = LLM(C.EVENT_MODEL)
    n = C.DETECT_SAMPLES_TEST if split == "test" else C.DETECT_SAMPLES_TRAIN
    recs = _pmap(lambda r: run_event_pipeline(r, llm, n), _rows(split))
    write_jsonl(C.DATA_DIR / f"events_{split}.jsonl", recs)


def stage_blocks(split: str):
    from .amr import SpringParser
    from .blocks import build_inputs, prepare
    parser = SpringParser()
    ev = {r["id"]: r for r in read_jsonl(C.DATA_DIR / f"events_{split}.jsonl")}
    preps, inputs = [], {"llama": [], "gpt": []}
    for row in _rows(split):
        p = prepare(row, ev[row["id"]], parser)
        preps.append(p)
        for s in inputs:
            inputs[s].append({"id": row["id"], "reference": row["reference"],
                              "article": row["article"], **{"inputs": build_inputs(row, p, s)}})
    write_jsonl(C.DATA_DIR / f"prep_{split}.jsonl", preps)
    for s, rows in inputs.items():
        write_jsonl(C.DATA_DIR / f"inputs_{s}_{split}.jsonl", rows)


def _examples(split, summarizer, condition):
    return [{"id": r["id"], "prompt": r["inputs"][condition]["prompt"],
             "reference": r["reference"], "article": r["article"]}
            for r in read_jsonl(C.DATA_DIR / f"inputs_{summarizer}_{split}.jsonl")]


def stage_train(condition: str, seed: int):
    from .train_lora import train
    assert condition != "DOC-PLAN", "DOC-PLAN reuses the DOC adapter"
    train(condition, seed, _examples("train", "llama", condition),
          _examples("val", "llama", condition), C.RUNS_DIR / "adapters")


def stage_generate(summarizer: str, condition: str, seed: int):
    from .generate import GptGenerator, LlamaGenerator, doc_plan
    ex = _examples("test", summarizer, "DOC" if condition == "DOC-PLAN" else condition)
    if summarizer == "llama":
        cond_for_adapter = "DOC" if condition == "DOC-PLAN" else condition
        gen = LlamaGenerator(C.RUNS_DIR / "adapters" / f"{cond_for_adapter}_seed{seed}" / "adapter")
    else:
        gen = GptGenerator(seed)
    if condition == "DOC-PLAN":
        plans, summ = doc_plan(gen, [e["article"] for e in ex])
    else:
        plans, summ = [None] * len(ex), gen.generate([e["prompt"] for e in ex])
    write_jsonl(C.RUNS_DIR / "gen" / f"{summarizer}_{condition}_seed{seed}.jsonl",
                [{"id": e["id"], "summary": s, "plan": p} for e, s, p in zip(ex, summ, plans)])


def _summaries(summarizer, condition, seed):
    path = C.RUNS_DIR / "gen" / f"{summarizer}_{condition}_seed{seed}.jsonl"
    return {r["id"]: r["summary"] for r in read_jsonl(path)}


def stage_judge(summarizer: str, second: bool = False):
    """The judge evaluates the first run (seed index 0) only."""
    from .judge import judge_comparison, second_judge_ids
    from .llm import LLM
    llm = LLM(C.JUDGE2 if second else C.JUDGE)
    arts = {r["id"]: r["article"] for r in _rows("test")}
    ids = sorted(arts)
    seed = C.SEEDS[0]
    comps = C.PRIMARY if second else C.PRIMARY + C.SECONDARY
    for x, y in comps:
        use = second_judge_ids(ids, f"{x}|{y}") if second else ids
        sx, sy = _summaries(summarizer, x, seed), _summaries(summarizer, y, seed)
        rows = _pmap(lambda i: judge_comparison(llm, arts, sx, sy, [i])[0], use, workers=8)
        tag = "judge2" if second else "judge"
        write_jsonl(C.RUNS_DIR / tag / f"{summarizer}_{x}_vs_{y}.jsonl", rows)


def stage_metrics(summarizer: str):
    from .judge import gold_event_recall
    from .llm import LLM
    from .metrics import aggregate_recall, alignscore, bertscore, qafacteval, rouge
    test = {r["id"]: r for r in _rows("test")}
    ids = sorted(test)
    train_refs = [r["reference"] for r in _rows("train")]
    gold_path = C.DATA_DIR / "gold_main_events.json"   # {id: [event description, ...]}
    gold = json.loads(gold_path.read_text()) if gold_path.exists() else {}
    judge = LLM(C.JUDGE)
    out = []
    for cond in C.CONDITIONS:
        for seed in C.SEEDS:
            s = _summaries(summarizer, cond, seed)
            hyps = [s[i] for i in ids]
            refs = [test[i]["reference"] for i in ids]
            arts = [test[i]["article"] for i in ids]
            per = rouge(hyps, refs)
            bs = bertscore(hyps, refs, train_refs)
            al = alignscore(hyps, arts, ckpt="AlignScore-large.ckpt")
            qa = qafacteval(hyps, arts, model_folder="qafacteval_models")
            rec = []
            for i, evs in gold.items():
                r = gold_event_recall(judge, s[i], evs)
                rec.append((round(r * len(evs)), len(evs)))
            for k, i in enumerate(ids):
                out.append({"condition": cond, "seed": seed, "id": i, **per[k],
                            "bertscore": bs[k], "alignscore": al[k], "qafacteval": qa[k]})
            out.append({"condition": cond, "seed": seed, "id": "_gold_recall",
                        **aggregate_recall(rec)})
    write_jsonl(C.RUNS_DIR / "metrics" / f"{summarizer}.jsonl", out)


def stage_report():
    from .metrics import mean_sd
    from .stats import paired_bootstrap, table_3_2
    report = {}
    for summ in ("llama", "gpt"):
        res = {}
        for x, y in C.PRIMARY + C.SECONDARY:
            p = C.RUNS_DIR / "judge" / f"{summ}_{x}_vs_{y}.jsonl"
            if p.exists():
                res[(x, y)] = read_jsonl(p)
        t32 = table_3_2(res)
        report[summ] = {"table_3_2": {f"{x} vs {y}": v for (x, y), v in t32.items()}}

        mp = C.RUNS_DIR / "metrics" / f"{summ}.jsonl"
        if not mp.exists():
            continue
        rows = [r for r in read_jsonl(mp) if r["id"] != "_gold_recall"]
        t33 = {}
        for cond in C.CONDITIONS:
            t33[cond] = {}
            for m in ("rouge1", "rouge2", "rougeL", "bertscore", "qafacteval", "alignscore"):
                per_seed = [sum(r[m] for r in rows if r["condition"] == cond and r["seed"] == s)
                            / max(1, sum(1 for r in rows if r["condition"] == cond and r["seed"] == s))
                            for s in C.SEEDS]
                t33[cond][m] = mean_sd(per_seed)
        report[summ]["table_3_3"] = t33

        def run_mean(cond):     # per-article ROUGE-L, mean over the three runs
            acc = {}
            for r in rows:
                if r["condition"] == cond:
                    acc.setdefault(r["id"], []).append(r["rougeL"])
            return {i: sum(v) / len(v) for i, v in acc.items()}
        full, doc = run_mean("FULL-AMR"), run_mean("DOC")
        ids = sorted(full)
        report[summ]["table_B10"] = paired_bootstrap([full[i] for i in ids],
                                                     [doc[i] for i in ids])
    out = C.RUNS_DIR / "report.json"
    out.write_text(json.dumps(report, indent=2, default=list))
    print(out.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage")
    ap.add_argument("--split", default="test")
    ap.add_argument("--condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summarizer", default="llama")
    ap.add_argument("--second", action="store_true")
    a = ap.parse_args()
    {"splits": lambda: build_splits(),
     "events": lambda: stage_events(a.split),
     "blocks": lambda: stage_blocks(a.split),
     "train": lambda: stage_train(a.condition, a.seed),
     "generate": lambda: stage_generate(a.summarizer, a.condition, a.seed),
     "judge": lambda: stage_judge(a.summarizer, a.second),
     "metrics": lambda: stage_metrics(a.summarizer),
     "report": stage_report}[a.stage]()


if __name__ == "__main__":
    main()
