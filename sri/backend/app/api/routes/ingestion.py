from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.schemas import IngestionStart
from app.core.security import require_admin
from app.ingestion.ingestion_service import IngestionOptions
from app.services import ingestion_service as svc

router = APIRouter(prefix="/api/ingestion", tags=["ingestion"])


@router.post("/upload")
async def upload(file: UploadFile = File(...), _: None = Depends(require_admin)) -> dict:
    """Validate a workbook (no ingestion yet). Returns file_id for /start."""
    data = await file.read()
    try:
        return svc.save_upload(file.filename or "upload.xlsx", data)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/start")
def start(req: IngestionStart, _: None = Depends(require_admin)) -> dict:
    try:
        path = svc.promote_upload(req.file_id) if (req.file_id and req.promote_upload) else svc.resolve_file(req.file_id)
        run_id = svc.start_run(IngestionOptions(
            excel_path=path, extraction_strategy=req.extraction_strategy, skip_graph=req.skip_graph,
            skip_embeddings=req.skip_embeddings, prune_missing=req.prune_missing, force=req.force))
    except svc.IngestionBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"run_id": run_id, "status": "running"}


@router.get("/status")
def status(run_id: str | None = None) -> dict:
    st = svc.run_status(run_id)
    return st or {"status": "never_run"}


@router.get("/report")
def report(run_id: str | None = None) -> dict:
    r = svc.run_report(run_id)
    if r is None:
        raise HTTPException(404, "no ingestion report yet")
    return r


@router.get("/runs")
def runs(limit: int = 20) -> dict:
    return {"items": svc.list_runs(limit)}
