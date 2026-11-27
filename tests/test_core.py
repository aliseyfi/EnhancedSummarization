"""Unit tests for the parts that need no model, GPU or API key."""
import math

import penman
import pytest

from ch3 import blocks, events, judge, stats
from ch3.amr import stem, subgraph, to_penman

AMR = """
(s / say-01
   :ARG0 (p / person :name (n / name :op1 "Smith"))
   :ARG1 (r / resign-01
            :ARG0 (m / minister
                     :ARG0-of (h / have-org-role-91 :ARG1 (c / country :name (n2 / name :op1 "Ruritania"))))
            :time (d / date-entity :weekday (f / friday))))
"""


def test_stem():
    assert stem("resign-01") == "resign" and stem("date-entity") == "date-entity"


def test_subgraph_depth_and_inversion():
    g = penman.decode(AMR)
    sg = subgraph(g, "r", depth=3)
    vs = {v for v, _, _ in sg.instances()}
    # r(0) -> m(1), d(1) -> f(2); h points INTO m canonically (:ARG0-of), so
    # it is not reachable downward from r and must be excluded.
    assert vs == {"r", "m", "d", "f"}
    assert sg.top == "r"
    sg1 = subgraph(g, "r", depth=1)
    assert {v for v, _, _ in sg1.instances()} == {"r", "m", "d"}
    # depth 3 from the root keeps the name string at distance 3 ("Smith")
    sg_s = subgraph(g, "s", depth=3)
    assert any(a[2] == '"Smith"' for a in sg_s.attributes())
    penman.decode(to_penman(sg))   # round-trips


def test_whole_word():
    assert events.whole_word_in("resigned", "The minister RESIGNED on Friday.")
    assert not events.whole_word_in("sign", "He resigned.")
    assert events.whole_word_in("took over", "Rebels took  over the city")


def test_select_and_fallback():
    acts = [{"trigger": t, "span": [i * 10, i * 10 + len(t)]} for i, t in
            enumerate(["attack", "killed", "said", "fled", "arrested", "bombed", "won"])]
    sel, fb = events.select_main(acts, "An attack killed two; police arrested, bombed, won, fled.")
    assert not fb and [e["trigger"] for e in sel] == ["attack", "killed", "fled", "arrested", "bombed"]
    sel, fb = events.select_main(acts, "Nothing matches here.")
    assert fb and len(sel) == 5 and sel[0]["trigger"] == "attack"


def test_vote_and_repair():
    art = "Police arrested a man after the attack."
    assert events._repair_span(art, "arrested", [7, 15]) == (7, 15)
    assert events._repair_span(art, "arrested", [9, 17]) == (7, 15)   # off by two
    assert events._repair_span(art, "fled", [0, 4]) is None
    s = [[(7, 15), (32, 38)], [(7, 15)], [(7, 15), (32, 38)], [(1, 2)], []]
    assert events.vote(s, 3) == [(7, 15)]


def test_random_draw_excludes_selected_and_is_stable():
    acts = [{"trigger": str(i), "span": [i, i + 1]} for i in range(10)]
    sel = acts[:3]
    a = events.draw_random(acts, sel, 3, seed=1, article_id="x")
    b = events.draw_random(acts, sel, 3, seed=1, article_id="x")
    assert a == b and not ({tuple(e["span"]) for e in a} & {(0, 1), (1, 2), (2, 3)})
    assert [e["span"][0] for e in a] == sorted(e["span"][0] for e in a)


def test_cap_block(monkeypatch):
    monkeypatch.setattr(blocks, "count_tokens", lambda t, s: len(t.split()))
    rend = ["a " * 30, "b " * 30, "c " * 300, "d"]
    block, n, trunc = blocks.cap_block(rend, "EVT-TEXT", "llama", cap=100)
    assert n == 2 and trunc and "c" not in block and "d" not in block  # first misfit ends it
    block, n, _ = blocks.cap_block(["x"], "EVT-AMR", "llama", cap=100)
    assert n == 1 and block.startswith("The following entries")  # preface counts
    block, n, trunc = blocks.cap_block(["x"], "EVT-AMR", "llama", cap=50)
    assert n == 0 and trunc and block == ""   # preface alone exceeds the cap


def test_wilson_and_tests():
    lo, hi = stats.wilson(60, 100)
    assert abs(lo - 0.5020) < 1e-3 and abs(hi - 0.6906) < 1e-3
    assert abs(stats.sign_test(60, 40) - 0.0569) < 1e-3
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.equivalent((0.46, 0.54)) and not stats.equivalent((0.44, 0.54))


def test_bootstrap_zero_difference():
    r = stats.paired_bootstrap([1.0] * 50, [1.0] * 50, resamples=200)
    assert r["diff"] == 0 and r["ci"] == (0.0, 0.0)


class FakeJudge:
    def __init__(self, replies): self.replies = iter(replies)
    def ask(self, *_a, **_k): return next(self.replies)


def _reply(overall):
    dims = {d: "tie" for d in ["faithfulness", "main_event_coverage", "relevance", "coherence"]}
    return '{"preferences": %s}' % str({**dims, "overall": overall}).replace("'", '"')


def test_judge_both_orders():
    # X wins in both orders (A first, then B when swapped) -> X
    r = judge.judge_pair(FakeJudge([_reply("A"), _reply("B")]), "art", "x", "y")
    assert r["overall"] == "X"
    # position bias: both orders say A -> disagreement -> tie
    r = judge.judge_pair(FakeJudge([_reply("A"), _reply("A")]), "art", "x", "y")
    assert r["overall"] == "tie"
    r = judge.judge_pair(FakeJudge(["garbage", _reply("B")]), "art", "x", "y")
    assert r["overall"] == "tie"


def test_kappa():
    assert stats.cohen_kappa(list("XXYY"), list("XXYY")) == 1.0
    assert math.isclose(stats.cohen_kappa(list("XYXY"), list("XXYY")), 0.0)


spacy = pytest.importorskip("spacy")


def test_align_and_render_text():
    from ch3.amr import align_trigger, render_text
    from ch3.data import nlp
    sent = "Smith said the minister resigned on Friday."
    g = penman.decode("""
(s / say-01 :ARG0 (p / person :name (n / name :op1 "Smith"))
   :ARG1 (r / resign-01 :ARG0 (m / minister)
            :time (d / date-entity :weekday (f / friday))))""")
    doc = nlp()(sent)
    span = (sent.index("resigned"), sent.index("resigned") + len("resigned"))
    var = align_trigger(g, "resigned", doc, span)
    assert var == "r"
    sg = subgraph(g, var)
    assert render_text(sg, var, "resigned", doc, span) == "resigned: minister; Friday"
    sp2 = (sent.index("said"), sent.index("said") + 4)
    assert align_trigger(g, "said", doc, sp2) == "s"
