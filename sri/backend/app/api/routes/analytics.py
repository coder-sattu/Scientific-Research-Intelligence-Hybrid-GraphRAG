from __future__ import annotations

from fastapi import APIRouter, Query
from sqlalchemy import func, select

from app.core.config import get_settings
from app.graph.store import get_graph_store
from app.llm.gemini_client import get_gemini
from app.models.app_tables import IngestionRun, QueryLog
from app.models.database import session_scope
from app.models.measurement import Measurement
from app.models.paper import Chunk, Paper, PaperEntity, Relation
from app.services import paper_service

router = APIRouter(tags=["analytics"])


@router.get("/api/dashboard/stats")
def dashboard() -> dict:
    with session_scope() as s:
        papers = s.scalar(select(func.count()).select_from(Paper)) or 0
        dois = s.scalar(select(func.count(func.distinct(Paper.doi_normalized)))) or 0
        dup = s.scalar(select(func.count()).select_from(Paper).where(Paper.duplicate_doi.is_(True))) or 0
        ents = s.scalar(select(func.count(func.distinct(PaperEntity.entity_id)))) or 0
        rels = s.scalar(select(func.count()).select_from(Relation)) or 0
        meas = s.scalar(select(func.count()).select_from(Measurement)) or 0
        chunks = s.scalar(select(func.count()).select_from(Chunk)) or 0
        last = s.execute(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1)).scalar_one_or_none()
        recent = s.execute(select(QueryLog).order_by(QueryLog.created_at.desc()).limit(8)).scalars().all()
        qstats = s.execute(select(QueryLog.status, func.count()).group_by(QueryLog.status)).all()
        avg = s.execute(select(func.avg(QueryLog.retrieval_ms), func.avg(QueryLog.total_ms), func.count())).one()
    try:
        gst = get_graph_store()
        gstats = gst.stats()
    except Exception as exc:
        gstats = {"backend": "error", "error": str(exc)}
    from app.retrieval.hybrid_retriever import get_index
    try:
        idx = get_index().status()
    except Exception as exc:
        idx = {"error": str(exc)}
    from app.graph.neo4j_client import get_neo4j
    neo = get_neo4j()
    return {
        "papers": papers, "unique_dois": dois, "duplicate_doi_records": dup, "entities": ents,
        "relationships": rels, "measurements": meas, "chunks": chunks,
        "indexed_vectors": idx.get("faiss_vectors", 0),
        "graph": {"backend": gstats.get("backend"), "total_nodes": gstats.get("total_nodes"),
                  "total_relationships": gstats.get("total_relationships")},
        "ingestion": {"run_id": last.run_id, "status": last.status, "stage": last.stage,
                      "finished_at": last.finished_at.isoformat() if last and last.finished_at else None}
        if last else {"status": "never_run"},
        "neo4j": {"connected": neo.available(), "uri": get_settings().NEO4J_URI, "error": neo.last_error},
        "gemini": get_gemini().ping(),
        "recent_queries": [{"question": q.question, "query_type": q.query_type, "status": q.status,
                            "total_ms": q.total_ms, "created_at": q.created_at.isoformat()} for q in recent],
        "retrieval": {"queries": avg[2] or 0, "avg_retrieval_ms": round(avg[0] or 0), "avg_total_ms": round(avg[1] or 0),
                      "by_status": dict(qstats)},
    }


@router.get("/api/analytics/overview")
def overview() -> dict:
    return paper_service.overview()


@router.get("/api/analytics/comparison")
def comparison(measurement_type: str = "overpotential", current_density: float | None = None,
               electrolyte: str | None = None, material: str | None = None, sample: str | None = None,
               paper_ids: list[str] | None = Query(None), min_confidence: float = Query(0.0, ge=0, le=1),
               attributed_only: bool = True, limit: int = Query(300, ge=1, le=2000)) -> dict:
    return paper_service.comparison(measurement_type, current_density, electrolyte, material, sample, paper_ids,
                                    min_confidence, attributed_only, limit)
