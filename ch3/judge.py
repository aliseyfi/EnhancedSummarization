"""Phase 5: blind pairwise judging in both orders, and gold event recall
(Section 3.5.2, prompt A.6).

    win rule:  pref(s, s') = s   if J(s, s') = s and J(s', s) = s
                           = s'  if both orders pick s'
                           = tie otherwise
    preference rate:  W / (W + L)   over non-tie pairs
"""
from __future__ import annotations

import random

from . import config as C
from . import prompts as P
from .llm import LLM, parse_json

VALID = {"A", "B", "tie"}


def _one_order(llm: LLM, article: str, first: str, second: str) -> dict | None:
    reply = llm.ask(P.JUDGE.format(article=article, summary_1=first, summary_2=second),
                    temperature=0.0, max_tokens=4096)
    try:
        obj = parse_json(reply)
        prefs = obj["preferences"]
    except (ValueError, KeyError, TypeError):
        return None
    out = {}
    for d in C.JUDGE_DIMENSIONS:
        v = str(prefs.get(d, "")).strip()
        v = "tie" if v.lower() == "tie" else v.upper()
        out[d] = v if v in VALID else None
    return out


def judge_pair(llm: LLM, article: str, s_x: str, s_y: str) -> dict:
    """Judge X vs Y in both orders. Returns, per dimension, 'X', 'Y' or 'tie'.
    A failed or unparseable order counts as disagreement, i.e. tie. [mine]"""
    xy = _one_order(llm, article, s_x, s_y)   # X shown as A
    yx = _one_order(llm, article, s_y, s_x)   # X shown as B
    res = {}
    for d in C.JUDGE_DIMENSIONS:
        a = xy and xy[d]
        b = yx and yx[d]
        pick1 = {"A": "X", "B": "Y"}.get(a, "tie")
        pick2 = {"A": "Y", "B": "X"}.get(b, "tie")
        res[d] = pick1 if pick1 == pick2 and pick1 != "tie" else "tie"
    res["_raw"] = {"xy": xy, "yx": yx}
    return res


def judge_comparison(llm: LLM, articles: dict[str, str], summ_x: dict[str, str],
                     summ_y: dict[str, str], ids: list[str]) -> list[dict]:
    rows = []
    for i in ids:
        r = judge_pair(llm, articles[i], summ_x[i], summ_y[i])
        rows.append({"id": i, **r})
    return rows


def second_judge_ids(ids: list[str], comparison: str,
                     frac: float = C.SECOND_JUDGE_FRACTION) -> list[str]:
    """Seeded 20% sample of the pairs of one comparison."""
    rng = random.Random(f"judge2:{comparison}")
    return sorted(rng.sample(ids, round(frac * len(ids))))


def gold_event_recall(llm: LLM, summary: str, gold_events: list[str]) -> float:
    """Share of an article's gold main events that the summary states.
    The chapter removed its formula because it is unknown whether recall was
    averaged per article or pooled; this returns the per-article value and
    metrics.aggregate_recall offers both."""
    hits = 0
    for ev in gold_events:
        ans = llm.ask(P.GOLD_RECALL.format(summary=summary, event=ev),
                      temperature=0.0, max_tokens=4)
        hits += ans.strip().lower().startswith("yes")
    return hits / len(gold_events) if gold_events else float("nan")
