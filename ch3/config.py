"""All fixed settings of the Chapter 3 experiments, in one place.

Values marked [chapter] are taken from Sections 3.4-3.5 or Appendix B.6.
Values marked [mine] are choices the chapter does not state; they are
listed again in README.md so they can be compared with the original code.
"""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # stage outputs (JSONL), one file per stage
CACHE_DIR = ROOT / "cache"        # raw API responses, keyed by request hash
RUNS_DIR = ROOT / "runs"          # adapters, generations, judgments, metrics

# ---------------------------------------------------------------- data
DATASET = ("abisee/cnn_dailymail", "3.0.0")        # [chapter] non-anonymized 3.0.0
N_TRAIN, N_VAL, N_TEST = 5_000, 500, 1_000          # [chapter]
SPLIT_SEED = 13                                     # [mine]
N_GOLD = 100                                        # [chapter] gold subset of test

# ---------------------------------------------------------------- budgets
ARTICLE_MAX_TOKENS = 1_024    # [chapter] Llama-3.1 tokenizer, all conditions
BLOCK_MAX_TOKENS = 256        # [chapter] each summarizer's own tokenizer
MAX_EVENTS = 5                # [chapter] selection cap
SUBGRAPH_DEPTH = 3            # [chapter] dist+ <= 3 below the event node

# ---------------------------------------------------------------- models
EVENT_MODEL = "deepseek/deepseek-v4-flash"   # [chapter] via OpenRouter
LLAMA = "meta-llama/Llama-3.1-8B-Instruct"   # [chapter] revision not recorded
GPT = "gpt-6.1-sol"                          # [chapter]
JUDGE = "claude-opus-5-5"                    # [chapter]
JUDGE2 = "grok-4.7"                          # [chapter]
SPRING_CHECKPOINT = "AMR3.parsing.pt"        # [chapter] SPRING, AMR 3.0 checkpoint

# ---------------------------------------------------------------- event pipeline
DETECT_SAMPLES_TEST = 5        # [chapter]
DETECT_VOTES_NEEDED = 3        # [chapter]
DETECT_SAMPLES_TRAIN = 1       # [chapter]
DETECT_TEMPERATURE = 0.7       # [mine] sampling is required for a 5-way vote
EVENT_TEMPERATURE = 0.0        # [mine] REALIS + selection summary
RAND_SEED = 1234               # [chapter says "fixed seed"; value is mine]

# ---------------------------------------------------------------- conditions
CONDITIONS = ["DOC", "DOC-PLAN", "EVT-TEXT", "EVT-AMR", "RAND-AMR", "FULL-AMR"]
BLOCK_CONDITIONS = ["EVT-TEXT", "EVT-AMR", "RAND-AMR", "FULL-AMR"]
PRIMARY = [("EVT-AMR", "DOC"), ("EVT-AMR", "EVT-TEXT"), ("EVT-AMR", "RAND-AMR")]
SECONDARY = [("EVT-AMR", "DOC-PLAN")]
SEEDS = [0, 1, 2]              # [chapter] three runs; values are mine


@dataclass(frozen=True)
class LoraConfig:              # [chapter] Appendix B.6
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple = ("q_proj", "v_proj")
    epochs: int = 3
    lr: float = 2e-4
    # The chapter says "batch size 4" and that per-device vs effective was not
    # recorded. I fix it explicitly: 4 per device, 1 device, no accumulation.
    per_device_batch: int = 4
    grad_accum: int = 1
    max_new_tokens: int = 256          # [mine]
    warmup_ratio: float = 0.03         # [mine]
    bf16: bool = True                  # [mine]


@dataclass(frozen=True)
class GptDecoding:             # [chapter] Appendix B.6
    temperature: float = 0.3
    top_p: float = 0.95
    max_tokens: int = 256      # [mine]


# Llama decoding is not stated beyond "all conditions share the model and
# decoding settings". Greedy keeps the three runs a pure fine-tuning-seed
# spread, as Table 3.3 describes. [mine]
LLAMA_DECODING = dict(do_sample=False, max_new_tokens=256)

JUDGE_DIMENSIONS = ["faithfulness", "main_event_coverage", "relevance",
                    "coherence", "overall"]
SECOND_JUDGE_FRACTION = 0.20   # [chapter] of Llama pairs per primary comparison
HUMAN_PAIRS = 150              # [chapter]

# ---------------------------------------------------------------- statistics
ALPHA = 0.05
WILSON_Z = 1.96
EQUIV_BAND = (0.45, 0.55)      # [chapter] smallest effect of interest: 5 points
BOOTSTRAP_RESAMPLES = 10_000   # [chapter]
BOOTSTRAP_SEED = 7             # [mine]
