"""Select final evidence: relevance threshold, per-paper diversity, adaptive top-k."""
from __future__ import annotations

from collections import Counter

from app.agents.router import QueryPlan
from app.models.evidence import EvidenceChunk
from app.retrieval.hybrid_retriever import Fused, RetrievalIndex


def select_evidence(ranked: list[tuple[Fused, float | None]], idx: RetrievalIndex, plan: QueryPlan,
                    min_score: float, paths: dict[str, list[str]]) -> tuple[list[EvidenceChunk], dict]:
    per_paper: Counter[str] = Counter()
    chosen: list[EvidenceChunk] = []
    dropped_low = dropped_div = 0
    reranked = any(s is not None for _, s in ranked)
    for f, s in ranked:
        if reranked and s is not None and s < min_score:
            dropped_low += 1
            continue
        meta = idx.chunks.get(f.chunk_id)
        if meta is None:
            continue
        if per_paper[meta.paper_id] >= plan.max_per_paper:
            dropped_div += 1
            continue
        ev = meta.to_evidence()
        ev.fused_score = round(f.score, 5)
        ev.rerank_score = None if s is None else round(float(s), 4)
        ev.sources = sorted(set(f.sources))
        ev.scores = {**{f"{k}_rank": float(v) for k, v in f.ranks.items()}, **f.raw}
        ev.graph_paths = paths.get(f.chunk_id, [])
        chosen.append(ev)
        per_paper[meta.paper_id] += 1
        if len(chosen) >= plan.top_k:
            break
    return chosen, {"selected": len(chosen), "dropped_below_threshold": dropped_low,
                    "dropped_for_diversity": dropped_div, "reranked": reranked,
                    "papers": len(per_paper), "min_rerank_score": min_score}
