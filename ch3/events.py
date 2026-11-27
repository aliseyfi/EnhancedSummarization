"""Phases 1-2: trigger detection, REALIS filter, main-event selection
(Sections 3.4.3-3.4.4, prompts A.1-A.3)."""
from __future__ import annotations

import random
import re
from collections import Counter

from . import config as C
from . import prompts as P
from .data import sentence_of, sentences
from .llm import LLM, parse_json


# ---------------------------------------------------------------- detection
def _repair_span(article: str, trigger: str, span) -> tuple[int, int] | None:
    """Return a span whose text equals `trigger`. LLM offsets are often off by
    a few characters; if the stated span does not match, take the occurrence
    of the trigger nearest to the stated start. Returns None if the trigger
    text does not occur at all. [mine: the chapter does not say how invalid
    spans were handled]"""
    if not trigger:
        return None
    try:
        s, e = int(span[0]), int(span[1])
        if article[s:e] == trigger:
            return s, e
    except (TypeError, ValueError, IndexError):
        s = 0
    hits = [m.start() for m in re.finditer(re.escape(trigger), article)]
    if not hits:
        return None
    best = min(hits, key=lambda h: abs(h - s))
    return best, best + len(trigger)


def parse_detection(article: str, reply: str) -> list[tuple[int, int]]:
    try:
        items = parse_json(reply)
    except ValueError:
        return []
    spans = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict):
            continue
        sp = _repair_span(article, str(it.get("trigger", "")), it.get("span"))
        if sp:
            spans.append(sp)
    return sorted(set(spans))


def vote(samples: list[list[tuple[int, int]]], needed: int) -> list[tuple[int, int]]:
    """Keep spans returned (same character span) by at least `needed` samples."""
    counts = Counter(sp for s in samples for sp in set(s))
    return sorted(sp for sp, n in counts.items() if n >= needed)


def detect(article: str, llm: LLM, n_samples: int) -> list[dict]:
    replies = [llm.ask(P.DETECT.format(article=article),
                       temperature=C.DETECT_TEMPERATURE if n_samples > 1 else 0.0,
                       max_tokens=4096, sample=k)
               for k in range(n_samples)]
    samples = [parse_detection(article, r) for r in replies]
    needed = C.DETECT_VOTES_NEEDED if n_samples > 1 else 1
    sents = sentences(article)
    out = []
    for s, e in vote(samples, needed):
        out.append({"trigger": article[s:e], "span": [s, e],
                    "sentence_id": sentence_of((s, e), sents)})
    return out


# ---------------------------------------------------------------- REALIS
REALIS_LABELS = ("ACTUAL", "GENERIC", "OTHER")


def parse_realis(reply: str) -> str:
    word = reply.strip().split()[0].strip(".:*\"'").upper() if reply.strip() else ""
    return word if word in REALIS_LABELS else "OTHER"  # unparseable -> not eligible


def classify_realis(article: str, events: list[dict], llm: LLM) -> list[dict]:
    sents = sentences(article)
    for ev in events:
        sid = ev["sentence_id"]
        sent = sents[sid]["text"] if sid is not None else ""
        reply = llm.ask(P.REALIS.format(article=article, sentence=sent,
                                        trigger=ev["trigger"], span=ev["span"]),
                        temperature=C.EVENT_TEMPERATURE, max_tokens=8)
        ev["realis"] = parse_realis(reply)
    return events


# ---------------------------------------------------------------- selection
def whole_word_in(trigger: str, text: str) -> bool:
    """Whole-word, case-insensitive match (Section 3.4.4). Multi-word triggers
    must match as a phrase; whitespace inside the trigger matches any run of
    whitespace."""
    pat = r"\s+".join(re.escape(w) for w in trigger.split())
    return re.search(rf"(?<!\w){pat}(?!\w)", text, flags=re.IGNORECASE) is not None


def select_main(actual: list[dict], selection_summary: str,
                k: int = C.MAX_EVENTS) -> tuple[list[dict], bool]:
    """Return (selected events in article order, used_fallback)."""
    actual = sorted(actual, key=lambda e: e["span"][0])
    hits = [e for e in actual if whole_word_in(e["trigger"], selection_summary)]
    if hits:
        return hits[:k], False
    return actual[:k], True


def selection_summary(article: str, llm: LLM) -> str:
    return llm.ask(P.SELECT_SUMMARY.format(article=article),
                   temperature=C.EVENT_TEMPERATURE, max_tokens=200)


def draw_random(actual: list[dict], selected: list[dict], n: int | None,
                seed: int, article_id: str, article_order: bool = True) -> list[dict]:
    """RAND-AMR events: uniform draw without replacement, fixed seed, from
    ACTUAL events not selected. The RNG is seeded per article so the draw does
    not depend on processing order. n=None returns the whole pool in random
    order (blocks.prepare walks it until enough events align)."""
    chosen = {tuple(e["span"]) for e in selected}
    pool = [e for e in actual if tuple(e["span"]) not in chosen]
    rng = random.Random(f"{seed}:{article_id}")
    pick = rng.sample(pool, len(pool) if n is None else min(n, len(pool)))
    return sorted(pick, key=lambda e: e["span"][0]) if article_order else pick


def run_event_pipeline(row: dict, llm: LLM, n_samples: int) -> dict:
    """Detection -> REALIS -> selection for one article. Random draws are made
    later, after AMR alignment, so their count matches the *aligned* selected
    events (see amr.py / blocks.py)."""
    art = row["article"]
    events = classify_realis(art, detect(art, llm, n_samples), llm)
    actual = [e for e in events if e["realis"] == "ACTUAL"]
    summ = selection_summary(art, llm)
    selected, fallback = select_main(actual, summ)
    return {"id": row["id"], "events": events, "selection_summary": summ,
            "selected": selected, "fallback": fallback}
