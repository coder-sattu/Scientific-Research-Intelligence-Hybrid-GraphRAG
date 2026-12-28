"""BM25 keyword retrieval with a scientific tokenizer.

Keeps formulas (ni3s2), sample labels (nis@cnts), DOIs and units as tokens,
and also indexes their parts so 'Ni3S2/NF' matches 'Ni3S2'.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.ingestion.normalizer import search_normalize

STOP = set("""a an the of and or in on at to for with by from as is are was were be been this that these those it its
which what who whom how why when where than then into over under between within without about after before
during not no do does did can could should would may might also both each other such their there have has had
reported report reports paper papers study""".split())
TOKEN_RX = re.compile(r"[a-z0-9α-ω][a-z0-9α-ω@+./\-]*[a-z0-9α-ω]|[a-z0-9α-ω]")


def sci_tokens(text: str) -> list[str]:
    t = search_normalize(text)
    out: list[str] = []
    for m in TOKEN_RX.finditer(t):
        tok = m.group(0).strip(".-/")
        if not tok or tok in STOP:
            continue
        out.append(tok)
        if re.search(r"[@/\-.]", tok) and not re.fullmatch(r"\d+(?:\.\d+)?", tok):
            for part in re.split(r"[@/\-.]+", tok):
                if part and part not in STOP and part != tok and len(part) > 1:
                    out.append(part)
    return out


class BM25Index:
    def __init__(self, ids: list[str], texts: list[str]):
        self.ids = ids
        self._bm25 = BM25Okapi([sci_tokens(t) or ["∅"] for t in texts]) if texts else None

    def search(self, query: str, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if self._bm25 is None:
            return []
        q = sci_tokens(query)
        if not q:
            return []
        scores = self._bm25.get_scores(q)
        order = scores.argsort()[::-1]
        out = []
        for i in order:
            s = float(scores[i])
            if s <= 0:
                break
            cid = self.ids[i]
            if allowed is not None and cid not in allowed:
                continue
            out.append((cid, s))
            if len(out) >= k:
                break
        return out
