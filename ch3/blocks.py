"""Renderings per condition and the 256-token block cap (Sections 3.4.6, 3.5.1).

    input(c, s) = article  ||  longest prefix r_1..r_m of the renderings with
                  l0(c) + sum_i |r_i|_s <= 256
    (l0 = length of the AMR preface, zero for EVT-TEXT; the first rendering
    that does not fit ends the block, so no partial subgraph is inserted)
"""
from __future__ import annotations

import penman

from . import config as C
from . import prompts as P
from .amr import SpringParser, align_trigger, render_text, subgraph, to_penman
from .data import count_tokens, nlp, sentences
from .events import draw_random

AMR_SEP = "\n\n"     # [mine] separator between subgraphs
TEXT_SEP = "\n"      # one line per event


def _event_record(ev: dict, sents: list[dict], amrs: dict[int, str | None]) -> dict | None:
    """Align one event to its sentence graph and build both renderings.
    Returns None if the sentence failed to parse or no node matches."""
    sid = ev["sentence_id"]
    if sid is None or amrs.get(sid) is None:
        return None
    sent = sents[sid]
    g = penman.decode(amrs[sid])
    sdoc = nlp()(sent["text"])
    local = (ev["span"][0] - sent["start"], ev["span"][1] - sent["start"])
    var = align_trigger(g, ev["trigger"], sdoc, local)
    if var is None:
        return None
    sg = subgraph(g, var)
    return {**ev, "node": var, "amr": to_penman(sg),
            "text": render_text(sg, var, ev["trigger"], sdoc, local)}


def prepare(row: dict, ev_rec: dict, parser: SpringParser,
            full_amr_sentences: int = 8) -> dict:
    """All uncapped renderings for one article.

    - EVT-TEXT / EVT-AMR: the selected events (<=5), minus those that cannot
      be aligned ("dropped after the five-event cap").
    - RAND-AMR: ACTUAL, non-selected events in a seeded random order; the
      first n that align are kept, n = number of aligned selected events.
      [mine: drawing only alignable events is how I read "matched to the
      number of selected EVT-AMR events ... where enough such events exist"]
    - FULL-AMR: whole sentence graphs in article order. Only the first
      `full_amr_sentences` are parsed, which is always more than fit in 256
      tokens (Appendix B.3 reports 2.3-2.4 delivered). [mine]
    """
    art = row["article"]
    sents = sentences(art)
    actual = [e for e in ev_rec["events"] if e["realis"] == "ACTUAL"]

    need = {e["sentence_id"] for e in actual if e["sentence_id"] is not None}
    need |= set(range(min(full_amr_sentences, len(sents))))
    need = sorted(need)
    amrs = dict(zip(need, parser.parse([sents[i]["text"] for i in need])))

    selected = [r for e in ev_rec["selected"] if (r := _event_record(e, sents, amrs))]
    n_unaligned = len(ev_rec["selected"]) - len(selected)

    pool = draw_random(actual, ev_rec["selected"], n=None, seed=C.RAND_SEED,
                       article_id=row["id"], article_order=False)
    rand = []
    for e in pool:
        if len(rand) == len(selected):
            break
        if (r := _event_record(e, sents, amrs)):
            rand.append(r)
    rand.sort(key=lambda e: e["span"][0])

    full = [amrs[i] for i in range(min(full_amr_sentences, len(sents)))
            if amrs.get(i) is not None]

    return {
        "id": row["id"],
        "n_selected": len(ev_rec["selected"]),
        "n_unaligned": n_unaligned,
        "renderings": {
            "EVT-TEXT": [e["text"] for e in selected],
            "EVT-AMR": [e["amr"] for e in selected],
            "RAND-AMR": [e["amr"] for e in rand],
            "FULL-AMR": full,
        },
        "events": {"selected": selected, "random": rand},
    }


def cap_block(renderings: list[str], condition: str, summarizer: str,
              cap: int = C.BLOCK_MAX_TOKENS) -> tuple[str, int, bool]:
    """Return (block text, events delivered, truncated?). The whole block
    string - preface, separators and renderings - is tokenized, so the count
    is exact rather than a sum of per-piece counts."""
    is_amr = condition != "EVT-TEXT"
    sep = AMR_SEP if is_amr else TEXT_SEP
    head = [P.AMR_PREFACE] if is_amr else []
    kept: list[str] = []
    for r in renderings:
        cand = sep.join(head + kept + [r])
        if count_tokens(cand, summarizer) > cap:
            break
        kept.append(r)
    # No event fits (or none exist): no block at all, rather than a preface
    # that announces graphs which are not there. [mine]
    block = sep.join(head + kept) if kept else ""
    return block, len(kept), len(kept) < len(renderings)


def summarizer_prompt(article: str, condition: str, block: str | None) -> str:
    if condition == "DOC":
        return P.SUMMARIZE_DOC.format(article=article)
    if condition in C.BLOCK_CONDITIONS:
        return P.SUMMARIZE_WITH_BLOCK.format(article=article, block=block or "")
    raise ValueError(f"{condition} has its own two-turn prompt")


def build_inputs(row: dict, prep: dict | None, summarizer: str) -> dict[str, dict]:
    """Single-turn inputs for DOC and the four block conditions."""
    out = {"DOC": {"prompt": summarizer_prompt(row["article"], "DOC", None),
                   "delivered": 0, "truncated": False}}
    for cond in C.BLOCK_CONDITIONS:
        rend = prep["renderings"][cond] if prep else []
        block, n, trunc = cap_block(rend, cond, summarizer)
        out[cond] = {"prompt": summarizer_prompt(row["article"], cond, block),
                     "block": block, "delivered": n, "truncated": trunc,
                     "available": len(rend)}
    return out
