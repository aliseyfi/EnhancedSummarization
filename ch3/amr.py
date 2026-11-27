"""Phase 3: AMR construction (Section 3.4.5) and the EVT-TEXT rendering
(Section 3.4.6, Figure 3.3).

    G_e = (V_e, A_e),  V_e = {u in V : dist+(v(e), u) <= 3},
                       A_e = {(u, l, u') in A : u, u' in V_e}
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import deque
from pathlib import Path

import penman
from penman.graph import Graph

from . import config as C

SENSE = re.compile(r"-\d+$")


def stem(concept: str) -> str:
    """'resign-01' -> 'resign'; 'date-entity' stays as is."""
    return SENSE.sub("", concept or "")


# ---------------------------------------------------------------- parser
class SpringParser:
    """SPRING (Bevilacqua et al., 2021), AMR 3.0 checkpoint, with an on-disk
    cache keyed by sentence text. Follows bin/predict_amrs_from_plaintext.py
    of the SPRING repository."""

    def __init__(self, checkpoint: str = C.SPRING_CHECKPOINT, device: str = "cuda",
                 beam: int = 5, cache: Path = C.CACHE_DIR / "spring.jsonl"):
        self.checkpoint, self.device, self.beam = checkpoint, device, beam
        self.cache_path = cache
        self.cache: dict[str, str] = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                r = json.loads(line)
                self.cache[r["k"]] = r["amr"]
        self._model = None

    def _load(self):
        import torch
        from spring_amr.utils import instantiate_model_and_tokenizer
        model, tok = instantiate_model_and_tokenizer(
            "facebook/bart-large", dropout=0.0, attention_dropout=0.0,
            penman_linearization=True, use_pointer_tokens=True)
        model.load_state_dict(torch.load(self.checkpoint, map_location="cpu")["model"])
        self._model, self._tok = model.to(self.device).eval(), tok

    @staticmethod
    def _k(sentence: str) -> str:
        return hashlib.sha1(sentence.encode()).hexdigest()

    def parse(self, sentences: list[str], batch_size: int = 16) -> list[str | None]:
        todo = [s for s in dict.fromkeys(sentences) if self._k(s) not in self.cache]
        if todo:
            self._parse_uncached(todo, batch_size)
        return [self.cache.get(self._k(s)) for s in sentences]

    def _parse_uncached(self, sents: list[str], batch_size: int) -> None:
        import torch
        from spring_amr.penman import encode
        if self._model is None:
            self._load()
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a") as f, torch.no_grad():
            for i in range(0, len(sents), batch_size):
                batch = sents[i:i + batch_size]
                x, _ = self._tok.batch_encode_sentences(batch, device=self.device)
                out = self._model.generate(**x, max_length=512, decoder_start_token_id=0,
                                           num_beams=self.beam)
                for s, toks in zip(batch, out):
                    graph, status, _ = self._tok.decode_amr(toks.tolist(),
                                                            restore_name_ops=False)
                    # A failed parse (status != OK) is stored as None and the
                    # event is treated as unaligned. [mine]
                    amr = encode(graph) if str(status).endswith("OK") else None
                    if amr is not None:
                        amr = "\n".join(l for l in amr.splitlines()
                                        if not l.startswith("#"))
                    self.cache[self._k(s)] = amr
                    f.write(json.dumps({"k": self._k(s), "snt": s, "amr": amr}) + "\n")


# ---------------------------------------------------------------- alignment
def _trigger_lemmas(trigger: str, sent_doc, span_in_sent: tuple[int, int]) -> list[str]:
    """Lemmas to try, head token first. `sent_doc` is a spaCy Doc of the
    sentence; `span_in_sent` the trigger's character span within it."""
    toks = [t for t in sent_doc if t.idx >= span_in_sent[0]
            and t.idx + len(t.text) <= span_in_sent[1]]
    if not toks:
        return [trigger.lower()]
    span = sent_doc.char_span(*span_in_sent, alignment_mode="expand")
    head = span.root if span is not None else toks[-1]
    lemmas = [head.lemma_.lower()] + [t.lemma_.lower() for t in toks if t is not head]
    lemmas.append(trigger.lower())
    return list(dict.fromkeys(lemmas))


def _occurrence_index(sent_doc, span_in_sent, lemma: str) -> int:
    """How many earlier tokens in the sentence share the head lemma; used to
    pick the k-th matching node when a concept repeats ("said ... said")."""
    return sum(1 for t in sent_doc if t.idx < span_in_sent[0] and t.lemma_.lower() == lemma)


def align_trigger(g: Graph, trigger: str, sent_doc, span_in_sent) -> str | None:
    """Lemma matching (Section 3.4.5): the node whose concept, without its
    sense suffix, equals a lemma of the trigger. Returns the variable, or None
    (the event is then dropped, after the five-event cap)."""
    order = [v for v, _, _ in g.instances()]        # depth-first, as written
    concept = {v: c for v, _, c in g.instances()}
    for lemma in _trigger_lemmas(trigger, sent_doc, span_in_sent):
        matches = [v for v in order if stem(concept[v]).lower() == lemma]
        if matches:
            k = _occurrence_index(sent_doc, span_in_sent, lemma)
            return matches[min(k, len(matches) - 1)]
    return None


# ---------------------------------------------------------------- subgraph
def subgraph(g: Graph, root: str, depth: int = C.SUBGRAPH_DEPTH) -> Graph:
    """G_e: nodes within `depth` directed hops of `root`, and every edge
    between kept nodes. Directions are the canonical (de-inverted) ones, so a
    surface ':ARG0-of' counts as an edge into the node, not out of it.
    Constants (attribute values) are leaf nodes: an attribute is kept when
    its source is at distance < depth."""
    out: dict[str, list[str]] = {}
    for s, _, t in g.edges():
        out.setdefault(s, []).append(t)
    dist = {root: 0}
    q = deque([root])
    while q:
        u = q.popleft()
        if dist[u] == depth:
            continue
        for w in out.get(u, []):
            if w not in dist:
                dist[w] = dist[u] + 1
                q.append(w)
    keep = set(dist)
    triples = [t for t in g.instances() if t[0] in keep]
    triples += [e for e in g.edges() if e[0] in keep and e[2] in keep]
    triples += [a for a in g.attributes() if a[0] in keep and dist[a[0]] < depth]
    return Graph(triples, top=root)


def to_penman(g: Graph) -> str:
    # Default penman indentation. Whitespace costs tokens under the cap; the
    # chapter does not state the layout. [mine]
    return penman.encode(g)


# ---------------------------------------------------------------- EVT-TEXT
TEXT_ROLES = (":ARG0", ":ARG1", ":time", ":location")


def _surface_keys(g: Graph, node: str) -> set[str]:
    """Concept stems, name strings and constants in the subtree of `node`."""
    concept = {v: c for v, _, c in g.instances()}
    out: dict[str, list[str]] = {}
    for s, _, t in g.edges():
        out.setdefault(s, []).append(t)
    keys, seen, q = set(), {node}, deque([node])
    while q:
        u = q.popleft()
        c = concept.get(u)
        if c and c not in ("name", "person", "thing", "date-entity", "and"):
            keys.add(stem(c).lower())
        for s, role, val in g.attributes():
            if s == u and role != ":instance":
                keys.add(str(val).strip('"').lower())
        for w in out.get(u, []):
            if w not in seen:
                seen.add(w)
                q.append(w)
    return {k for k in keys if k and k not in ("-", "+")}


def filler(g: Graph, node: str, sent_doc, trigger_span) -> str:
    """Recover article words for a role filler. The rule used in the chapter
    was not recorded (Appendix B.6); mine: find sentence tokens (outside the
    trigger) whose lemma or lowercased text is a surface key of the filler's
    subtree, and return the article text from the first to the last such
    token if that is at most 12 tokens long, else the matched tokens in
    order. Falls back to the concept stem. Article casing is kept."""
    keys = _surface_keys(g, node)
    hits = [t for t in sent_doc
            if not (trigger_span[0] <= t.idx < trigger_span[1])
            and (t.lemma_.lower() in keys or t.text.lower() in keys)]
    if not hits:
        concept = {v: c for v, _, c in g.instances()}
        return stem(concept.get(node, ""))
    i, j = hits[0].i, hits[-1].i
    if j - i + 1 <= 12:
        return sent_doc[i:j + 1].text
    return " ".join(t.text for t in hits)


def render_text(g: Graph, root: str, trigger: str, sent_doc, trigger_span) -> str:
    """'{trigger}: {ARG0}; {ARG1}; {time}; {location}', missing roles
    omitted, no role labels (Section 3.4.6)."""
    fields = []
    for role in TEXT_ROLES:
        tgt = next((t for s, r, t in g.edges() if s == root and r == role), None)
        if tgt is not None:
            fields.append(filler(g, tgt, sent_doc, trigger_span))
    return f"{trigger}: " + "; ".join(fields) if fields else trigger
