"""FastAPI application entrypoint."""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import analytics, chat, evaluation, graph, health, ingestion, papers, search, system
from app.core.config import get_settings
from app.core.hardware import HardwareConfigurationError, get_hardware_manager
from app.core.logging import setup_logging
from app.llm.gemini_client import GeminiError

log = logging.getLogger("app")


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    setup_logging(s.LOG_LEVEL, json_output=s.APP_ENV == "production")
    hw = get_hardware_manager()  # raises HardwareConfigurationError when GPU required but unusable
    log.info("Starting %s (%s) on %s [%s]", s.APP_NAME, s.APP_ENV, hw.device, hw.config.device_name)
    from app.ingestion.ingestion_service import mark_interrupted_runs
    from app.models.database import init_db
    init_db()
    n = mark_interrupted_runs()
    if n:
        log.warning("%d interrupted ingestion run(s) marked; re-run ingestion to resume", n)

    def warm() -> None:
        try:
            from app.retrieval.hybrid_retriever import get_index
            get_index()
            if s.PRELOAD_MODELS:
                from app.core.model_registry import EMBEDDER, RERANKER
                EMBEDDER.get()
                RERANKER.get()
        except Exception as exc:
            log.warning("warm-up incomplete: %s", exc)

    threading.Thread(target=warm, daemon=True, name="warmup").start()
    yield
    from app.graph.neo4j_client import get_neo4j
    get_neo4j().close()


def create_app() -> FastAPI:
    s = get_settings()
    app = FastAPI(title="Scientific Research Intelligence API", version="1.0.0", lifespan=lifespan,
                  description="Hybrid GraphRAG over the nickel-sulfide OER research dataset "
                              "(FAISS + BM25 + Neo4j + Gemini) with .env-controlled CPU/GPU execution.")
    origins = {s.FRONTEND_URL, "http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"}
    app.add_middleware(CORSMiddleware, allow_origins=sorted(origins), allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(GeminiError)
    async def gemini_err(_: Request, exc: GeminiError):
        return JSONResponse(status_code=503, content={"error": exc.user_message, "detail": str(exc)[:500]})

    @app.exception_handler(HardwareConfigurationError)
    async def hw_err(_: Request, exc: HardwareConfigurationError):
        return JSONResponse(status_code=500, content={"error": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception):
        log.exception("Unhandled error")
        return JSONResponse(status_code=500, content={"error": "Internal server error",
                                                      "detail": str(exc)[:500] if s.DEBUG else None})

    for r in (health, system, chat, papers, graph, ingestion, search, evaluation, analytics):
        app.include_router(r.router)
    return app


app = create_app()
