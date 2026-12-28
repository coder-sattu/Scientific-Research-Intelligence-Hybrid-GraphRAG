"""Hybrid retrieval: FAISS vectors + BM25 + graph + structured measurements, fused by weighted RRF."""
from __future__ import annotations

import logging
import re
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select

from app.agents.router import QueryPlan
from app.core.config import get_settings
from app.core.model_registry import EMBEDDER, RERANKER
from app.graph.store import get_graph_store
from app.ingestion.entity_extractor import find_formulas
from app.ingestion.normalizer import compact_key, search_normalize
from app.ingestion.sections import label as section_label
from app.models.database import session_scope
from app.models.evidence import EvidenceChunk
from app.models.measurement import Measurement
from app.models.paper import Chunk, Paper
from app.retrieval.graph_retriever import GraphRetriever, Lexicon
from app.retrieval.keyword_search import BM25Index
from app.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)

MTYPE_RX = {
    "overpotential": r"overpotential|η|\bonset\b",
    "tafel_slope": r"tafel",
    "double_layer_capacitance": r"\bcdl\b|double[- ]layer|capacitance|ecsa",
    "charge_transfer_resistance": r"\brct\b|charge[- ]transfer|resistance|impedance|eis",
    "faradaic_efficiency": r"faradaic|\bfe\b",
    "stability_duration": r"stabil|durab|long[- ]term|chrono|hours?",
    "stability_cycles": r"cycles?",
}


@dataclass
class ChunkMeta:
    chunk_id: str
    paper_id: str
    title: str
    doi: str | None
    section: str
    source_column: str
    excel_row: int
    text: str
    evidence_refs: list[str]
    locations: list[str]

    def to_evidence(self) -> EvidenceChunk:
        return EvidenceChunk(chunk_id=self.chunk_id, paper_id=self.paper_id, title=self.title, doi=self.doi,
                             section=self.section, section_label=section_label(self.section),
                             source_column=self.source_column, excel_row=self.excel_row, text=self.text,
                             evidence_refs=self.evidence_refs, locations=self.locations)


@dataclass
class Fused:
    chunk_id: str
    score: float
    sources: list[str]
    ranks: dict[str, int]
    raw: dict[str, float]
    paths: list[str] = field(default_factory=list)


class RetrievalIndex:
    """In-memory retrieval state rebuilt from SQLite/FAISS after ingestion."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.chunks: dict[str, ChunkMeta] = {}
        self.chunks_by_paper: dict[str, list[tuple[str, str]]] = defaultdict(list)
        self.bm25: BM25Index | None = None
        self.vectors: VectorStore | None = None
        self.lexicon: Lexicon | None = None
        self.loaded_at: float | None = None
        self.load_error: str | None = None

    def load(self) -> "RetrievalIndex":
        with self.lock:
            t = time.perf_counter()
            with session_scope() as s:
                rows = s.execute(select(Chunk, Paper.title, Paper.doi).join(Paper, Paper.paper_id == Chunk.paper_id)
                                 .order_by(Paper.excel_row, Chunk.source_column, Chunk.chunk_index)).all()
            self.chunks = {}
            self.chunks_by_paper = defaultdict(list)
            for c, title, doi in rows:
                self.chunks[c.chunk_id] = ChunkMeta(c.chunk_id, c.paper_id, title, doi, c.section, c.source_column,
                                                    c.excel_row, c.text, c.evidence_refs or [], c.locations or [])
                self.chunks_by_paper[c.paper_id].append((c.chunk_id, c.section))
            ids = list(self.chunks)
            texts = [f"{m.title} {m.doi or ''} {section_label(m.section)} {m.text}" for m in self.chunks.values()]
            self.bm25 = BM25Index(ids, texts)
            s = get_settings()
            self.vectors = VectorStore(s.faiss_dir, s.EMBEDDING_MODEL)
            self.vectors.load()
            self.lexicon = Lexicon().load()
            self.loaded_at = time.time()
            log.info("Retrieval index loaded: %d chunks, %d vectors (%.1fs)", len(self.chunks), self.vectors.size,
                     time.perf_counter() - t)
            return self

    @property
    def ready(self) -> bool:
        return bool(self.chunks)

    def status(self) -> dict[str, Any]:
        return {"chunks": len(self.chunks), "bm25_ready": self.bm25 is not None and bool(self.chunks),
                "faiss_vectors": self.vectors.size if self.vectors else 0,
                "faiss_meta": {k: v for k, v in (self.vectors.meta if self.vectors else {}).items()
                               if k not in ("ids", "hashes")},
                "lexicon_terms": len(self.lexicon.by_key) if self.lexicon else 0, "loaded_at": self.loaded_at}


_INDEX: RetrievalIndex | None = None
_INDEX_LOCK = threading.Lock()


def get_index() -> RetrievalIndex:
    global _INDEX
    with _INDEX_LOCK:
        if _INDEX is None:
            _INDEX = RetrievalIndex().load()
        return _INDEX


def reload_index() -> RetrievalIndex:
    global _INDEX
    with _INDEX_LOCK:
        _INDEX = RetrievalIndex().load()
        return _INDEX


# Individual retrievers
def vector_search(question: str, k: int, idx: RetrievalIndex | None = None) -> tuple[list[tuple[str, float]], dict]:
    idx = idx or get_index()
    t = time.perf_counter()
    if idx.vectors is None or idx.vectors.size == 0:
        return [], {"error": "FAISS index is empty; run ingestion with embeddings"}
    try:
        emb = EMBEDDER.get()
    except Exception as exc:
        return [], {"error": f"embedding model unavailable: {exc}"}
    qv = emb.encode([question], is_query=True)[0]
    res = idx.vectors.search(qv, k)
    return res, {"ms": int((time.perf_counter() - t) * 1000), "device": getattr(emb, "device_str", None)}


def keyword_search(question: str, k: int, idx: RetrievalIndex | None = None) -> tuple[list[tuple[str, float]], dict]:
    idx = idx or get_index()
    t = time.perf_counter()
    res = idx.bm25.search(question, k) if idx.bm25 else []
    return res, {"ms": int((time.perf_counter() - t) * 1000)}


def graph_search(question: str, plan: QueryPlan, k: int, idx: RetrievalIndex | None = None,
                 store: Any = None) -> tuple[list[tuple[str, float]], dict, dict[str, list[str]]]:
    idx = idx or get_index()
    t = time.perf_counter()
    store = store or get_graph_store()
    gr = GraphRetriever(store, idx.lexicon or Lexicon(), idx.chunks_by_paper)
    hits, trace = gr.search(question, plan, k)
    trace["ms"] = int((time.perf_counter() - t) * 1000)
    return [(h.chunk_id, h.score) for h in hits if h.chunk_id in idx.chunks], trace, {h.chunk_id: h.paths for h in hits}


def measurement_search(question: str, plan: QueryPlan, k: int,
                       idx: RetrievalIndex | None = None) -> tuple[list[tuple[str, float]], dict, list[dict]]:
    """Structured filter over extracted measurements (rule/LLM extracted, with provenance)."""
    idx = idx or get_index()
    t = time.perf_counter()
    q = search_normalize(question)
    types = [mt for mt, rx in MTYPE_RX.items() if re.search(rx, q, re.I)] or ["overpotential"]
    if plan.query_type == "durability":
        types = [t for t in types if t.startswith("stability")] or ["stability_duration", "stability_cycles"]
    formulas = {f.lower() for f, _ in find_formulas(question)}
    if idx.lexicon:
        linked = idx.lexicon.link(question)
        formulas |= {idx.lexicon.names.get(i, "").lower() for i in linked.get("Material", [])}
    reaction = "HER" if re.search(r"\bher\b|hydrogen evolution", q, re.I) else "OER"
    alkaline = plan.electrolyte == "alkaline"
    durability_only = all(t.startswith("stability") for t in types)
    tokens = {compact_key(x) for x in re.findall(r"[^\s,;?!()]+", question) if len(compact_key(x)) >= 3}
    with session_scope() as s:
        stmt = select(Measurement).where(Measurement.measurement_type.in_(types))
        rows = s.execute(stmt).scalars().all()
        scored: list[tuple[float, Measurement]] = []
        for m in rows:
            if m.reaction and m.reaction != reaction and not durability_only:
                continue
            sc = 0.5 if durability_only else 0.0
            lab = search_normalize(m.sample_label or "")
            lab_key = compact_key(m.sample_label or "")
            if formulas and any(f in lab for f in formulas):
                sc += 2.0
            if lab_key and lab_key in tokens:
                sc += 3.0
            if plan.current_density and m.current_density == plan.current_density[0]:
                sc += 1.5
            if plan.electrolyte and m.electrolyte:
                if alkaline and re.search(r"KOH|NaOH|LiOH|alkaline", m.electrolyte, re.I):
                    sc += 1.0
                elif compact_key(m.electrolyte) == compact_key(plan.electrolyte):
                    sc += 1.0
            if sc <= 0:
                continue
            sc += m.confidence
            scored.append((sc, m))
        scored.sort(key=lambda x: -x[0])
        top = scored[: k * 3]
        records = [{
            "measurement_id": m.measurement_id, "paper_id": m.paper_id, "sample": m.sample_label,
            "type": m.measurement_type, "reaction": m.reaction, "value": m.value, "unit": m.unit,
            "current_density": m.current_density, "current_density_unit": m.current_density_unit,
            "electrolyte": m.electrolyte, "ir_compensation": m.ir_compensation, "condition_source": m.condition_source,
            "confidence": m.confidence, "chunk_id": m.chunk_id, "source_text": m.source_text,
            "extraction_method": m.extraction_method, "score": round(sc, 3),
        } for sc, m in top]
    chunk_scores: dict[str, float] = {}
    for r in records:
        if r["chunk_id"] and r["chunk_id"] in idx.chunks:
            chunk_scores[r["chunk_id"]] = max(chunk_scores.get(r["chunk_id"], 0), r["score"])
    res = sorted(chunk_scores.items(), key=lambda x: -x[1])[:k]
    return res, {"ms": int((time.perf_counter() - t) * 1000), "types": types, "matched": len(scored)}, records


# Fusion / rerank
def rrf_fuse(results: dict[str, list[tuple[str, float]]], weights: dict[str, float], k_rrf: int = 60) -> list[Fused]:
    acc: dict[str, Fused] = {}
    for src, lst in results.items():
        w = weights.get(src, 1.0)
        for rank, (cid, raw) in enumerate(lst, start=1):
            f = acc.get(cid) or Fused(cid, 0.0, [], {}, {})
            f.score += w / (k_rrf + rank)
            f.sources.append(src)
            f.ranks[src] = rank
            f.raw[src] = round(float(raw), 4)
            acc[cid] = f
    return sorted(acc.values(), key=lambda f: -f.score)


def rerank(question: str, fused: list[Fused], idx: RetrievalIndex, top_n: int) -> tuple[list[tuple[Fused, float | None]], dict]:
    cands = fused[:top_n]
    t = time.perf_counter()
    if not cands:
        return [], {"skipped": "no candidates"}
    try:
        rr = RERANKER.get()
    except Exception as exc:
        return [(f, None) for f in cands], {"skipped": f"reranker unavailable: {exc}"}
    passages = [f"{idx.chunks[f.chunk_id].title}\n{idx.chunks[f.chunk_id].text}" for f in cands]
    scores = rr.score(question, passages)
    out = sorted(zip(cands, scores), key=lambda x: -x[1])
    return out, {"ms": int((time.perf_counter() - t) * 1000), "device": getattr(rr, "device_str", None),
                 "model": getattr(rr, "model_name", None), "candidates": len(cands)}
