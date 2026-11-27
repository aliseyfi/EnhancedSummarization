# Chapter 3 experiments: my implementation

This is a from-scratch implementation of the experiments in **Chapter 3: Event-Enhanced Summarization with Large Language Models**. It is written only from the chapter text (Sections 3.4–3.5) and its appendices (prompts in A, settings in B.6), without seeing the original code. It is meant to be compared against that code.

Status: the code is written and its pure-logic parts are unit tested (`pytest tests`, 12 passing). Nothing that needs a GPU, an API key, SPRING, or the CNN/DailyMail download has been run.

## Layout

| File | Chapter section | What it does |
|---|---|---|
| `ch3/config.py` | 3.5.1, B.6 | Every fixed setting. `[chapter]` marks a value taken from the text; `[mine]` marks one the text does not give |
| `ch3/prompts.py` | App. A | The prompts, verbatim |
| `ch3/llm.py` | B.6 | Cached clients for OpenRouter (DeepSeek), OpenAI, Anthropic and xAI |
| `ch3/data.py` | 3.5.1 | Samples of 5,000 / 500 / 1,000 articles, truncation to 1,024 Llama tokens at a character offset, sentence splitting, token counting per summarizer |
| `ch3/events.py` | 3.4.3–3.4.4, A.1–A.3 | Detection with the 5-sample ≥3 vote, REALIS filter, whole-word selection with fallback, random draw |
| `ch3/amr.py` | 3.4.5, Fig. 3.3 | SPRING wrapper, trigger→node lemma alignment, depth-3 subgraph `G_e`, EVT-TEXT rendering |
| `ch3/blocks.py` | 3.4.6, 3.5.1, B.3 | Renderings per condition, the 256-token cap (preface included, first misfit ends the block), summarizer prompts |
| `ch3/train_lora.py` | 3.5.1, B.6 | LoRA (r=16, α=32, dropout 0.05, q/v), loss on the summary only, epoch selected on validation ROUGE-L |
| `ch3/generate.py` | 3.5.1, A.4–A.5 | Llama generation (greedy), GPT-6.1 Sol (T=0.3, top-p=0.95, seeded), DOC-PLAN in two turns |
| `ch3/judge.py` | 3.5.2, A.6 | Pairwise judge in both orders, agreement rule, 20% sample for the second judge, gold event recall |
| `ch3/metrics.py` | 3.5.2, B.6 | ROUGE (rougeL, not Lsum, with stemming), BERTScore (roberta-large, IDF, unrescaled), AlignScore, QAFactEval, recall aggregation both ways |
| `ch3/stats.py` | 3.5.2, B.10 | Exact sign test, Holm, Wilson, the 45–55% equivalence rule, paired bootstrap, Cohen's κ |
| `ch3/run.py` | — | Stage driver: `splits → events → blocks → train → generate → judge → metrics → report` |

## Running

```bash
pip install -r requirements.txt && python -m spacy download en_core_web_sm
export OPENROUTER_API_KEY=... OPENAI_API_KEY=... ANTHROPIC_API_KEY=... XAI_API_KEY=...
python -m ch3.run splits
for s in train val test; do python -m ch3.run events --split $s; python -m ch3.run blocks --split $s; done
for c in DOC EVT-TEXT EVT-AMR RAND-AMR FULL-AMR; do for k in 0 1 2; do python -m ch3.run train --condition $c --seed $k; done; done
for m in llama gpt; do for c in DOC DOC-PLAN EVT-TEXT EVT-AMR RAND-AMR FULL-AMR; do for k in 0 1 2; do
  python -m ch3.run generate --summarizer $m --condition $c --seed $k; done; done; done
python -m ch3.run judge --summarizer llama; python -m ch3.run judge --summarizer gpt
python -m ch3.run judge --summarizer llama --second
python -m ch3.run metrics --summarizer llama; python -m ch3.run metrics --summarizer gpt
python -m ch3.run report
```

Gold main events (human annotation) go in `data/gold_main_events.json` as `{article_id: [event description, ...]}`.

## Decisions the chapter leaves open

These are the places where my code had to choose something. Each is also the first place to look for a difference from your code, and for a sentence the chapter may need.

**Data and budget**
1. **Sampling seed and gold subset.** The 5,000 / 500 / 1,000 samples use a fixed seed (13). The 100 gold articles are a seeded random draw from the 1,000 test articles; the chapter does not say how they were chosen.
2. **Article truncation** cuts at the character offset of the 1,024th Llama token, so the kept text is an exact prefix of the article. Decoding the token ids back to text would also work, but it can change whitespace and shift trigger spans.
3. **GPT-6.1 Sol tokenizer for the cap.** There is no public tiktoken entry for it, so I fall back to `o200k_base`.
4. **The whole block is tokenized at once**, preface and separators included, rather than summing per-piece counts. The two differ by a few tokens at each joint. That can change whether the last event fits.
5. **Separators** are `\n\n` between AMR subgraphs and `\n` between EVT-TEXT lines. PENMAN uses the library's default indentation, and whitespace costs tokens under the cap.
6. **Empty block.** If no event fits, the block is empty (no lone preface). The chapter does not say what happens in that case.

**Event pipeline**

7. **Detection temperature** is 0.7. Five samples only make sense when sampling, and the chapter gives no temperature for them. Training articles use one sample at temperature 0.
8. **Bad spans.** When the model's offsets don't match its trigger text, I repair them to the nearest occurrence of the trigger. If the trigger text does not occur, the trigger is dropped. Voting happens on the repaired spans.
9. **`sentence_id`** is recomputed from the span with spaCy; the model's own value is ignored.
10. **Validation articles** go through the one-sample training pipeline. The chapter does not say which pipeline they used.
11. **An unparseable REALIS reply** counts as OTHER, so the event is not eligible.
12. **Whole-word match** uses `(?<!\w)…(?!\w)`, case-insensitive. Multi-word triggers must match as a phrase, with any whitespace between words.
13. **Selection summary** uses `max_tokens=200` and temperature 0.

**AMR**

14. **Alignment.** I try the lemma of the trigger's syntactic head first, then the other tokens' lemmas, then the lowercased trigger. Each is compared with node concepts stripped of their sense suffix. When a concept repeats in the sentence ("said … said"), the k-th occurrence of the lemma maps to the k-th matching node in depth-first order.
15. **Edge direction in `dist⁺`.** I use canonical, de-inverted edges, so a node attached by `:ARG0-of` is *not* below the event. Constants count as leaf nodes. `:polarity -` on the event is therefore always kept.
16. **A failed SPRING parse** (status not OK) is treated as an unaligned event.
17. **EVT-TEXT fillers.** The chapter notes that the rule "was not recorded" (B.6). Mine: tokens of the sentence, outside the trigger, whose lemma or text matches a concept, name or constant in the filler's subtree. The output is the article text from the first to the last match if that span is at most 12 tokens, otherwise the matched tokens in order. If nothing matches, I use the bare concept.
18. **RAND-AMR count.** I walk the unselected ACTUAL events in seeded random order and keep the first *n* that align, with *n* = number of *aligned* selected events. Drawing *n* first and then dropping the unaligned ones would deliver fewer.
19. **FULL-AMR** parses only the first 8 sentences, which is always more than fit in the cap (B.3 reports about 2.4 graphs delivered).

**Training and generation**

20. **Batch size** is 4 per device on one device, with no gradient accumulation. B.6 says the original did not record which it was.
21. **Settings B.6 does not give:** cosine schedule with 3% warmup, bf16, and loss on the summary tokens only (the prompt is masked). The last matches "next-token loss on the training summary y".
22. **Model selection** saves a checkpoint at each of the three epochs, generates the 500 validation summaries for each, and keeps the best ROUGE-L.
23. **Llama decoding** is greedy with 256 new tokens, so the three Llama runs differ only by fine-tuning seed, as Table 3.3 says.
24. **DOC-PLAN for Llama**, run *k*, uses the DOC adapter of seed *k*. B.6 says this pairing was not recorded.

**Evaluation**

25. **Judge decoding.** The judge runs at temperature 0. A failed or unparseable judgment in either order makes that pair a tie.
26. **The second-judge 20% sample** is seeded per comparison.
27. **The gold recall prompt** wraps the A.6 question with `Summary:` and `Event:` fields. Recall is computed both per article (macro) and pooled (micro), because the chapter removed its formula for lack of knowing which one was used.
28. **BERTScore IDF** comes from the training *reference summaries*; B.6 says "training split" without saying which side.
29. **Bootstrap p-value** is two-sided: twice the share of resampled mean differences on the other side of zero, with a 95% percentile interval.
