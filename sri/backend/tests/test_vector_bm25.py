"""FAISS persistence/atomicity and BM25 tokenization/retrieval."""
from __future__ import annotations

import numpy as np

from app.retrieval.keyword_search import BM25Index, sci_tokens
from app.retrieval.vector_store import VectorStore


def test_vector_store_roundtrip(tmp_path):
    vs = VectorStore(tmp_path, "m1")
    v = np.eye(4, dtype=np.float32)
    vs.upsert(["a", "b", "c", "d"], v, ["h1", "h2", "h3", "h4"])
    assert vs.search(v[1], 1)[0][0] == "b"
    vs.upsert(["b"], v[2:3], ["h2b"])  # replace, no duplicate
    assert vs.size == 4 and vs.needs_embedding("b", "h2") and not vs.needs_embedding("b", "h2b")
    assert vs.remove(["d"]) == 1
    vs.save()
    vs2 = VectorStore(tmp_path, "m1")
    assert vs2.load() and vs2.size == 3
    assert {c for c, _ in vs2.search(v[2], 3, allowed={"a", "c"})} == {"a", "c"}
    assert not list(tmp_path.glob(".index-*"))  # no temp files left


def test_vector_store_model_mismatch(tmp_path):
    vs = VectorStore(tmp_path, "m1")
    vs.upsert(["a"], np.ones((1, 4), dtype=np.float32), ["h"])
    vs.save()
    other = VectorStore(tmp_path, "m2")
    assert other.load() is False and other.meta.get("model_mismatch")


def test_scientific_tokens():
    toks = sci_tokens("NiS@CNTs on Ni₃S₂/NF, DOI 10.1016/j.ijhydene.2024.04.131 at 10 mA cm⁻²")
    assert "nis@cnts" in toks and "cnts" in toks and "ni3s2/nf" in toks and "ni3s2" in toks and "nf" in toks
    assert "10.1016/j.ijhydene.2024.04.131" in toks


def test_bm25_exact_material():
    idx = BM25Index(["1", "2", "3"], ["NiS@CNTs η = 330 mV", "Co9S8/Ni3S2@NF heterostructure", "RuO2 benchmark"])
    assert idx.search("Ni3S2", 2)[0][0] == "2"
    assert idx.search("NiS@CNTs overpotential", 1)[0][0] == "1"
    assert idx.search("zzzz", 3) == []
