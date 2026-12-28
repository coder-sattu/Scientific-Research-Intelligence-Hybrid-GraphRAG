"""Shared fixtures: isolated SQLite/FAISS dirs, fakes for Gemini/models/Neo4j. No paid APIs, no GPU needed."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import openpyxl
import pytest

BACKEND = Path(__file__).resolve().parents[1]
REAL_XLSX = BACKEND / "data" / "DATASET-1_with_DOI.xlsx"
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(scope="session")
def real_xlsx() -> Path:
    if not REAL_XLSX.exists():
        pytest.skip("dataset workbook not present")
    return REAL_XLSX


@pytest.fixture(scope="session")
def small_xlsx(tmp_path_factory, real_xlsx) -> Path:
    """First 24 records + both duplicate-DOI rows + some shifted rows, same headers."""
    wb = openpyxl.load_workbook(real_xlsx)
    ws = wb["Sheet1"]
    keep = list(range(2, 26)) + [195, 196, 197, 376, 377]
    out = openpyxl.Workbook()
    o = out.active
    o.title = "Sheet1"
    for row in ws.iter_rows(min_row=1, max_row=1, values_only=True):
        o.append(list(row))
    for r in keep:
        o.append([c.value for c in ws[r]])
    p = tmp_path_factory.mktemp("xlsx") / "small.xlsx"
    out.save(p)
    return p


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """Fresh settings + DB + singletons per test."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'app.db'}")
    monkeypatch.setenv("FAISS_INDEX_PATH", str(tmp_path / "faiss"))
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GEMINI_MODEL", "")
    monkeypatch.setenv("NEO4J_PASSWORD", "")
    monkeypatch.setenv("USE_GPU", "false")
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    from app.core import config, hardware
    from app.core.model_registry import EMBEDDER, RERANKER
    from app.graph import neo4j_client
    from app.llm import gemini_client
    from app.models import database
    from app.retrieval import hybrid_retriever
    config.get_settings.cache_clear()
    database.reset_db()
    database.init_db()
    hardware.reset_hardware_manager()
    EMBEDDER.set(None)
    RERANKER.set(None)
    EMBEDDER._failed_at = RERANKER._failed_at = None
    gemini_client.set_gemini(None)
    neo4j_client.set_neo4j(None)
    hybrid_retriever._INDEX = None
    from app.agents.workflow import build_workflow
    build_workflow.cache_clear()
    yield tmp_path
    database.reset_db()
    config.get_settings.cache_clear()


@pytest.fixture()
def fake_models(env):
    from fakes import HashEmbedder, OverlapReranker
    from app.core.model_registry import EMBEDDER, RERANKER
    EMBEDDER.set(HashEmbedder())
    RERANKER.set(OverlapReranker())
    return EMBEDDER, RERANKER


@pytest.fixture()
def ingested(env, fake_models, small_xlsx):
    from app.core.model_registry import EMBEDDER
    from app.ingestion.ingestion_service import IngestionOptions, IngestionPipeline
    from app.retrieval.hybrid_retriever import reload_index
    rep = IngestionPipeline(embedder_factory=EMBEDDER.get).run(IngestionOptions(excel_path=str(small_xlsx)))
    reload_index()
    return rep


def gemini_with(mode: str):
    from fakes import FakeSDK
    from app.llm.gemini_client import GeminiClient, set_gemini
    sdk = FakeSDK(mode)
    set_gemini(GeminiClient(sdk_client=sdk))
    return sdk
