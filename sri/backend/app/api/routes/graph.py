from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.schemas import GraphQuery
from app.core.config import get_settings
from app.core.security import require_admin
from app.graph.store import NAMED_QUERY_PARAMS, Neo4jGraphStore, get_graph_store

router = APIRouter(prefix="/api/graph", tags=["graph"])
WRITE_RX = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|CALL\s+dbms|CALL\s+apoc)\b", re.I)


@router.get("/stats")
def stats() -> dict:
    return get_graph_store().stats()


@router.get("/named-queries")
def named() -> dict:
    return {"queries": [{"name": k, "params": v} for k, v in NAMED_QUERY_PARAMS.items()]}


@router.get("/search")
def search(q: str = Query(..., min_length=1), labels: list[str] | None = Query(None),
           limit: int = Query(20, ge=1, le=100)) -> dict:
    st = get_graph_store()
    return {"backend": st.backend, "items": st.search(q, labels, limit)}


@router.post("/query")
def query(req: GraphQuery, _: None = Depends(require_admin)) -> dict:
    st = get_graph_store()
    if req.query_name:
        if req.query_name not in NAMED_QUERY_PARAMS:
            raise HTTPException(400, f"Unknown query. Available: {list(NAMED_QUERY_PARAMS)}")
        return {"backend": st.backend, "query_name": req.query_name,
                "rows": st.named_query(req.query_name, req.params, req.limit)}
    if req.cypher:
        if not get_settings().ALLOW_RAW_CYPHER:
            raise HTTPException(403, "Raw Cypher disabled (set ALLOW_RAW_CYPHER=true)")
        if not isinstance(st, Neo4jGraphStore):
            raise HTTPException(503, "Raw Cypher requires a reachable Neo4j")
        if WRITE_RX.search(req.cypher):
            raise HTTPException(400, "Only read-only Cypher is allowed")
        return {"backend": st.backend, "rows": st.raw_read(req.cypher, req.params)[: req.limit]}
    raise HTTPException(400, "Provide query_name or cypher")


@router.get("/explore/{entity_id:path}")
def explore(entity_id: str, limit: int = Query(40, ge=1, le=200), rel_types: list[str] | None = Query(None),
            labels: list[str] | None = Query(None)) -> dict:
    res = get_graph_store().explore(entity_id, limit, rel_types, labels)
    if res is None:
        raise HTTPException(404, "entity not found")
    return res
