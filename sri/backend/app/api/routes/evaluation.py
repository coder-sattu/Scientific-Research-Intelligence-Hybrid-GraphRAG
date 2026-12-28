from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import func, select

from app.api.schemas import EvalRun
from app.core.security import require_admin
from app.evaluation.benchmark import CONFIGS, load_questions, start_eval
from app.models.app_tables import EvaluationRun, LLMUsage, QueryLog
from app.models.database import session_scope

router = APIRouter(prefix="/api/evaluation", tags=["evaluation"])


@router.get("/metrics")
def metrics() -> dict:
    with session_scope() as s:
        runs = s.execute(select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(10)).scalars().all()
        usage = s.execute(select(LLMUsage.purpose, func.count(), func.sum(LLMUsage.total_tokens),
                                 func.sum(LLMUsage.prompt_tokens), func.sum(LLMUsage.output_tokens),
                                 func.avg(LLMUsage.latency_ms)).group_by(LLMUsage.purpose)).all()
        failures = s.scalar(select(func.count()).select_from(LLMUsage).where(LLMUsage.success.is_(False))) or 0
        q = s.execute(select(QueryLog.query_type, func.count(), func.avg(QueryLog.retrieval_ms), func.avg(QueryLog.total_ms))
                      .group_by(QueryLog.query_type)).all()
        latest = next((r for r in runs if r.status == "completed"), None)
        return {
            "latest": {"run_id": latest.run_id, "created_at": latest.created_at.isoformat(),
                       "results": latest.results} if latest else None,
            "runs": [{"run_id": r.run_id, "status": r.status, "options": r.options, "error": r.error,
                      "created_at": r.created_at.isoformat(),
                      "finished_at": r.finished_at.isoformat() if r.finished_at else None} for r in runs],
            "llm_usage": [{"purpose": p, "calls": c, "total_tokens": t or 0, "prompt_tokens": pt or 0,
                           "output_tokens": ot or 0, "avg_latency_ms": round(lat or 0)} for p, c, t, pt, ot, lat in usage],
            "api_failures": failures,
            "query_latency": [{"query_type": t, "count": c, "avg_retrieval_ms": round(r or 0), "avg_total_ms": round(a or 0)}
                              for t, c, r, a in q],
            "configs": {k: v["label"] for k, v in CONFIGS.items()},
            "benchmark_size": len(load_questions()),
        }


@router.get("/questions")
def questions() -> dict:
    return {"items": load_questions()}


@router.post("/run")
def run(req: EvalRun, _: None = Depends(require_admin)) -> dict:
    return {"run_id": start_eval(req.configs, req.with_answers, req.limit), "status": "running"}
