from __future__ import annotations

from fastapi import APIRouter
from fastapi.concurrency import run_in_threadpool

from app.api.schemas import HybridSearch
from app.services.search_service import hybrid_search

router = APIRouter(prefix="/api/search", tags=["search"])


@router.post("/hybrid")
async def hybrid(req: HybridSearch) -> dict:
    """Retrieval only (no LLM): vector + BM25 + graph + measurements, RRF, optional rerank."""
    return await run_in_threadpool(hybrid_search, req.query, req.strategies, req.top_k, req.rerank)
