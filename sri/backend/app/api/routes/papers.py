from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from app.services import paper_service

router = APIRouter(prefix="/api/papers", tags=["papers"])


@router.get("")
def list_papers(q: str | None = None, doi: str | None = None, material: str | None = None,
                method: str | None = None, topic: str | None = None, duplicate_only: bool = False,
                page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=200)) -> dict:
    return paper_service.list_papers(q, doi, material, method, topic, duplicate_only, page, page_size)


@router.get("/search")
def search(q: str = Query(..., min_length=2), limit: int = Query(20, ge=1, le=100)) -> dict:
    return {"query": q, "items": paper_service.search_papers(q, limit)}


@router.get("/facets")
def facets(limit: int = Query(40, ge=1, le=200)) -> dict:
    return paper_service.facets(limit)


@router.get("/{paper_id}")
def detail(paper_id: str) -> dict:
    d = paper_service.paper_detail(paper_id)
    if d is None:
        raise HTTPException(404, "paper not found")
    return d
