"""Benchmark runner comparing retrieval configurations A–E (+ optional answer evaluation).

A: BM25 only   B: Vector only   C: Vector + BM25   D: Graph only   E: Hybrid GraphRAG (router + rerank)
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from app.agents.router import analyze
from app.core.config import get_settings
from app.core.model_registry import EMBEDDER
from app.evaluation.metrics import (
    cosine, precision_at_k, reciprocal_rank, recall_at_k, summarize, unique_papers,
)
from app.models.app_tables import EvaluationRun, LLMUsage
from app.models.database import session_scope
from app.retrieval import hybrid_retriever as HR

log = logging.getLogger(__name__)
QFILE = Path(__file__).with_name("benchmark_questions.json")
CONFIGS = {
    "A_bm25": {"label": "A. BM25 only", "strategies": ["keyword"], "rerank": False},
    "B_vector": {"label": "B. Vector RAG only", "strategies": ["vector"], "rerank": False},
    "C_vector_bm25": {"label": "C. Vector + BM25", "strategies": ["vector", "keyword"], "rerank": False},
    "D_graph": {"label": "D. GraphRAG only", "strategies": ["graph"], "rerank": False},
    "E_hybrid": {"label": "E. Hybrid GraphRAG (router + rerank)", "strategies": None, "rerank": True},
    "F_bm25_graph": {"label": "F. BM25 + Graph (no vectors; extra)", "strategies": ["keyword", "graph"], "rerank": False},
}


def load_questions() -> list[dict[str, Any]]:
    return json.loads(QFILE.read_text(encoding="utf-8")) if QFILE.exists() else []


def _retrieve(q: str, cfg: dict[str, Any], idx: HR.RetrievalIndex, store) -> tuple[list[str], dict[str, Any]]:
    s = get_settings()
    plan = analyze(q, s.RETRIEVAL_TOP_K, s.RERANK_TOP_K)
    strategies = cfg["strategies"] or plan.strategies
    results: dict[str, list] = {}
    info: dict[str, Any] = {}
    for st in strategies:
        if st == "vector":
            r, tr = HR.vector_search(q, plan.retrieval_k or 20, idx)
            if tr.get("error"):
                raise RuntimeError(tr["error"])
        elif st == "keyword":
            r, tr = HR.keyword_search(q, plan.retrieval_k or 20, idx)
        elif st == "graph":
            r, tr, _ = HR.graph_search(q, plan, plan.retrieval_k or 20, idx, store)
        else:
            r, tr, _ = HR.measurement_search(q, plan, plan.retrieval_k or 20, idx)
        results[st] = r
        info[st] = tr
    weights = plan.weights if cfg["strategies"] is None else {k: 1.0 for k in strategies}
    fused = HR.rrf_fuse(results, weights, s.RRF_K)
    if cfg["rerank"]:
        ranked, rtr = HR.rerank(q, fused, idx, min(len(fused), 40))
        info["rerank"] = rtr
        order = [f.chunk_id for f, _ in ranked] + [f.chunk_id for f in fused[40:]]
    else:
        order = [f.chunk_id for f in fused]
    return unique_papers(idx.chunks[c].paper_id for c in order if c in idx.chunks), info


def run_benchmark(configs: list[str] | None = None, with_answers: bool = False, limit: int | None = None,
                  run_id: str | None = None) -> dict[str, Any]:
    from app.graph.store import get_graph_store
    qs = load_questions()
    if limit:
        qs = qs[:limit]
    idx = HR.get_index()
    store = get_graph_store()
    configs = configs or list(CONFIGS)
    out: dict[str, Any] = {"questions": len(qs), "configs": {}, "graph_backend": store.backend,
                           "started_at": datetime.now(timezone.utc).isoformat(),
                           "note": "Silver-standard relevance from dataset records; paper-level metrics at k=5."}
    answerable = [q for q in qs if q["relevant_paper_ids"]]
    for name in configs:
        cfg = CONFIGS[name]
        per_cat: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
        overall: dict[str, list[float]] = defaultdict(list)
        status, err = "completed", None
        t_all = time.perf_counter()
        try:
            for q in answerable:
                t = time.perf_counter()
                ranked, _ = _retrieve(q["question"], cfg, idx, store)
                lat = (time.perf_counter() - t) * 1000
                rel = set(q["relevant_paper_ids"])
                for k_, v in (("recall@5", recall_at_k(ranked, rel)), ("precision@5", precision_at_k(ranked, rel)),
                              ("mrr", reciprocal_rank(ranked, rel)), ("latency_ms", lat)):
                    overall[k_].append(v)
                    per_cat[q["category"]][k_].append(v)
        except Exception as exc:
            status, err = "unavailable", str(exc)
        out["configs"][name] = {
            "label": cfg["label"], "status": status, "error": err,
            "overall": {k: summarize(v) for k, v in overall.items()},
            "by_category": {c: {k: summarize(v) for k, v in m.items()} for c, m in sorted(per_cat.items())},
            "seconds": round(time.perf_counter() - t_all, 1),
        }
    if with_answers:
        out["answers"] = _answer_eval(qs)
    out["finished_at"] = datetime.now(timezone.utc).isoformat()
    return out


def _answer_eval(qs: list[dict[str, Any]]) -> dict[str, Any]:
    from app.llm.gemini_client import get_gemini
    from app.services.chat_service import ask
    if not get_gemini().configured:
        return {"status": "skipped", "reason": "Gemini not configured"}
    with session_scope() as s:
        tok0 = s.scalar(select(func.coalesce(func.sum(LLMUsage.total_tokens), 0))) or 0
        fail0 = s.scalar(select(func.count()).select_from(LLMUsage).where(LLMUsage.success.is_(False))) or 0
    faith, cit, rel, num_hit, unans, lat = [], [], [], [], [], []
    statuses: dict[str, int] = defaultdict(int)
    try:
        emb = EMBEDDER.get()
    except Exception:
        emb = None
    for q in qs:
        t = time.perf_counter()
        r = ask(q["question"], persist=False)
        lat.append((time.perf_counter() - t) * 1000)
        statuses[r["status"]] += 1
        if q["category"] == "unanswerable":
            unans.append(1.0 if r["status"] == "insufficient_evidence" else 0.0)
            continue
        v = r["validation"] or {}
        if v.get("total_claims"):
            faith.append(v["supported_claims"] / v["total_claims"])
        cited = {c["paper_id"] for c in r["citations"]}
        if cited:
            cit.append(len(cited & set(q["relevant_paper_ids"])) / len(cited))
        if emb is not None and r.get("direct_answer"):
            a, b = emb.encode([q["question"], r["direct_answer"]])
            rel.append(cosine(a, b))
        if q.get("expected_value"):
            num_hit.append(1.0 if q["expected_value"] in (r.get("answer_markdown") or "") else 0.0)
    with session_scope() as s:
        tok1 = s.scalar(select(func.coalesce(func.sum(LLMUsage.total_tokens), 0))) or 0
        fail1 = s.scalar(select(func.count()).select_from(LLMUsage).where(LLMUsage.success.is_(False))) or 0
    return {"status": "completed", "faithfulness": summarize(faith), "citation_accuracy": summarize(cit),
            "answer_relevancy": summarize(rel), "numeric_value_match": summarize(num_hit),
            "unanswerable_correctly_declined": summarize(unans), "avg_latency_ms": summarize(lat),
            "statuses": dict(statuses), "gemini_tokens": tok1 - tok0, "api_failures": fail1 - fail0,
            "definitions": {
                "faithfulness": "share of generated claims whose cited evidence contains them (citation validator)",
                "citation_accuracy": "share of cited papers that are in the benchmark's relevant set",
                "answer_relevancy": "cosine similarity of question and direct answer (local embedder)"}}


def start_eval(configs: list[str] | None, with_answers: bool, limit: int | None) -> str:
    import threading
    run_id = "eval_" + uuid.uuid4().hex[:10]
    with session_scope() as s:
        s.add(EvaluationRun(run_id=run_id, status="running",
                            options={"configs": configs, "with_answers": with_answers, "limit": limit}))

    def work():
        try:
            res = run_benchmark(configs, with_answers, limit, run_id)
            with session_scope() as s:
                r = s.get(EvaluationRun, run_id)
                r.status, r.results, r.finished_at = "completed", res, datetime.now(timezone.utc)
        except Exception as exc:
            log.exception("evaluation failed")
            with session_scope() as s:
                r = s.get(EvaluationRun, run_id)
                r.status, r.error, r.finished_at = "failed", str(exc), datetime.now(timezone.utc)

    threading.Thread(target=work, daemon=True, name=run_id).start()
    return run_id
