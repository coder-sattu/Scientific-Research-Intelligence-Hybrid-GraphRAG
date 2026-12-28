"""Ingestion run management: uploads, background runs, status and reports."""
from __future__ import annotations

import hashlib
import logging
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.core.config import get_settings
from app.core.model_registry import EMBEDDER
from app.graph.neo4j_client import get_neo4j
from app.ingestion.excel_loader import ExcelLoadError, load_workbook
from app.ingestion.graph_builder import Neo4jGraphWriter
from app.ingestion.ingestion_service import IngestionOptions, IngestionPipeline, Progress, new_run_id
from app.ingestion.normalizer import normalize_workbook
from app.ingestion.validator import validate
from app.llm.gemini_client import get_gemini
from app.models.app_tables import IngestionRun
from app.models.database import session_scope

log = logging.getLogger(__name__)
_run_lock = threading.Lock()
_active: dict[str, Any] = {"run_id": None, "thread": None}


class IngestionBusy(RuntimeError):
    pass


def uploads_dir() -> Path:
    d = get_settings().resolve("./data/uploads")
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_upload(filename: str, data: bytes) -> dict[str, Any]:
    if not filename.lower().endswith((".xlsx", ".xlsm")):
        raise ValueError("Only .xlsx/.xlsm workbooks are supported")
    if len(data) > get_settings().MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File exceeds {get_settings().MAX_UPLOAD_MB} MB")
    sha = hashlib.sha256(data).hexdigest()
    path = uploads_dir() / f"{sha[:16]}.xlsx"
    path.write_bytes(data)
    try:
        wb = load_workbook(path, get_settings().EXCEL_SHEET_NAME)
        papers, cols = normalize_workbook(wb)
        report = validate(wb, papers, cols)
    except (ExcelLoadError, ValueError) as exc:
        path.unlink(missing_ok=True)
        raise ValueError(str(exc)) from exc
    return {"file_id": sha[:16], "filename": filename, "path": str(path), "validation": report}


def resolve_file(file_id: str | None) -> str:
    if not file_id:
        return str(get_settings().excel_path)
    if not file_id.isalnum():
        raise ValueError("invalid file_id")
    p = uploads_dir() / f"{file_id}.xlsx"
    if not p.exists():
        raise ValueError(f"Uploaded file {file_id} not found")
    return str(p)


def promote_upload(file_id: str) -> str:
    """Copy an uploaded workbook over the configured source file."""
    src = Path(resolve_file(file_id))
    dst = get_settings().excel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return str(dst)


def _update(run_id: str, **fields: Any) -> None:
    with session_scope() as s:
        r = s.get(IngestionRun, run_id)
        if r is not None:
            for k, v in fields.items():
                setattr(r, k, v)


def start_run(opts: IngestionOptions) -> str:
    with _run_lock:
        th = _active.get("thread")
        if th is not None and th.is_alive():
            raise IngestionBusy(f"Ingestion {_active['run_id']} is already running")
        run_id = new_run_id()
        with session_scope() as s:
            s.add(IngestionRun(run_id=run_id, status="running", stage="pending",
                               source_file=opts.excel_path or str(get_settings().excel_path),
                               options={k: v for k, v in opts.__dict__.items()}, progress={}, errors=[]))
        th = threading.Thread(target=_execute, args=(run_id, opts), daemon=True, name=f"ingest-{run_id}")
        _active.update(run_id=run_id, thread=th)
        th.start()
        return run_id


def _execute(run_id: str, opts: IngestionOptions) -> None:
    last = {"t": 0.0}

    def on_progress(p: Progress) -> None:
        import time
        now = time.monotonic()
        if now - last["t"] > 0.5 or p.stage in ("completed",):
            last["t"] = now
            _update(run_id, stage=p.stage, progress=p.as_dict())

    try:
        writer = Neo4jGraphWriter(get_neo4j())
        pipe = IngestionPipeline(neo4j_writer=writer, embedder_factory=EMBEDDER.get, gemini=get_gemini(),
                                 on_progress=on_progress)
        report = pipe.run(opts)
        status = "completed" if not report.get("pipeline_errors") else "partial"
        _update(run_id, status=status, stage="completed", report=report, progress=pipe.p.as_dict(),
                errors=report.get("pipeline_errors", []), finished_at=datetime.now(timezone.utc))
        from app.retrieval.hybrid_retriever import reload_index
        reload_index()
    except Exception as exc:
        log.exception("Ingestion %s failed", run_id)
        _update(run_id, status="failed", errors=[f"{type(exc).__name__}: {exc}"],
                finished_at=datetime.now(timezone.utc))


def run_sync(opts: IngestionOptions) -> dict[str, Any]:
    """CLI helper: run in the foreground."""
    run_id = new_run_id()
    with session_scope() as s:
        s.add(IngestionRun(run_id=run_id, status="running", stage="pending",
                           source_file=opts.excel_path or str(get_settings().excel_path), options=opts.__dict__))
    _execute(run_id, opts)
    return run_status(run_id) or {}


def _run_dict(r: IngestionRun, with_report: bool) -> dict[str, Any]:
    d = {"run_id": r.run_id, "status": r.status, "stage": r.stage, "source_file": r.source_file,
         "options": r.options, "progress": r.progress, "errors": r.errors,
         "started_at": r.started_at.isoformat() if r.started_at else None,
         "finished_at": r.finished_at.isoformat() if r.finished_at else None}
    if with_report:
        d["report"] = r.report
    return d


def run_status(run_id: str | None = None) -> dict[str, Any] | None:
    with session_scope() as s:
        if run_id:
            r = s.get(IngestionRun, run_id)
        else:
            r = s.execute(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1)).scalar_one_or_none()
        return _run_dict(r, False) if r else None


def run_report(run_id: str | None = None) -> dict[str, Any] | None:
    with session_scope() as s:
        if run_id:
            r = s.get(IngestionRun, run_id)
        else:
            r = s.execute(select(IngestionRun).where(IngestionRun.report.is_not(None))
                          .order_by(IngestionRun.started_at.desc()).limit(1)).scalar_one_or_none()
        return _run_dict(r, True) if r else None


def list_runs(limit: int = 20) -> list[dict[str, Any]]:
    with session_scope() as s:
        rows = s.execute(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(limit)).scalars().all()
        return [_run_dict(r, False) for r in rows]
