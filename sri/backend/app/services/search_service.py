"""Retrieval-only hybrid search API."""
from __future__ import annotations

import time
from typing import Any

from app.agents.router import analyze
from app.core.config import get_settings
from app.retrieval import hybrid_retriever as HR
from app.retrieval.evidence_selector import select_evidence


def hybrid_search(query: str, strategies: list[str] | None, top_k: int, rerank: bool) -> dict[str, Any]:
    s = get_settings()
    t0 = time.perf_counter()
    plan = analyze(query, s.RETRIEVAL_TOP_K, s.RERANK_TOP_K)
    strategies = strategies or plan.strategies or ["vector", "keyword"]
    idx = HR.get_index()
    results, traces, paths, measurements = {}, {}, {}, []
    for st in strategies:
        if st == "vector":
            results[st], traces[st] = HR.vector_search(query, s.RETRIEVAL_TOP_K, idx)
        elif st == "keyword":
            results[st], traces[st] = HR.keyword_search(query, s.RETRIEVAL_TOP_K, idx)
        elif st == "graph":
            results[st], traces[st], paths = HR.graph_search(query, plan, s.RETRIEVAL_TOP_K, idx)
        elif st == "measurement":
            results[st], traces[st], measurements = HR.measurement_search(query, plan, s.RETRIEVAL_TOP_K, idx)
    fused = HR.rrf_fuse(results, {k: plan.weights.get(k, 1.0) for k in strategies}, s.RRF_K)
    if rerank:
        ranked, traces["rerank"] = HR.rerank(query, fused, idx, min(len(fused), 40))
    else:
        ranked = [(f, None) for f in fused]
    plan.top_k, plan.max_per_paper = top_k, max(plan.max_per_paper, 3)
    ev, traces["selection"] = select_evidence(ranked, idx, plan, s.MIN_RERANK_SCORE, paths)
    return {"query": query, "query_type": plan.query_type, "strategies": strategies,
            "results": [e.model_dump() for e in ev], "measurements": measurements[:20], "traces": traces,
            "counts": {k: len(v) for k, v in results.items()}, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}
