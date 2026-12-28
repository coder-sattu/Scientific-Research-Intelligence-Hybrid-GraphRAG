"""Pipeline: idempotency, checkpoint resume, Neo4j MERGE statements, FAISS persistence."""
from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import func, select

from app.ingestion.graph_builder import Neo4jGraphWriter
from app.ingestion.ingestion_service import IngestionOptions, IngestionPipeline


class FakeNeo4jClient:
    def __init__(self, fail_on_call: int | None = None):
        self.statements: list[tuple[str, dict[str, Any]]] = []
        self.calls = 0
        self.fail_on_call = fail_on_call
        self.last_error = None

    def available(self, max_age: float = 15.0) -> bool:
        return True

    def write(self, cypher: str, **params):
        self.statements.append((cypher, params))
        return [{"deleted": 0}]

    def read(self, cypher: str, **params):
        return []

    def write_tx(self, stmts):
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("simulated Neo4j outage")
        self.statements.extend(stmts)


def _counts():
    from app.models.database import session_scope
    from app.models.measurement import Measurement
    from app.models.paper import Chunk, Paper, PaperEntity, Relation
    with session_scope() as s:
        return {m.__name__: s.scalar(select(func.count()).select_from(m))
                for m in (Paper, Chunk, PaperEntity, Relation, Measurement)}


def test_full_pipeline_and_idempotency(env, fake_models, small_xlsx):
    from app.core.model_registry import EMBEDDER
    neo = FakeNeo4jClient()
    pipe = IngestionPipeline(neo4j_writer=Neo4jGraphWriter(neo), embedder_factory=EMBEDDER.get)
    r1 = pipe.run(IngestionOptions(excel_path=str(small_xlsx)))
    c1 = _counts()
    assert c1["Paper"] == 29 and c1["Chunk"] > 300 and c1["Measurement"] > 50
    assert r1["embeddings"]["status"] == "completed" and r1["embeddings"]["index_size"] == c1["Chunk"]
    assert r1["graph"]["neo4j_written"] is True
    writes = [c for c, _ in neo.statements if "UNWIND" in c]
    assert writes and all("MERGE" in c for c in writes)
    assert not any("CREATE (" in c for c in writes)
    assert any("CREATE CONSTRAINT" in c for c, _ in neo.statements)
    # second run: nothing changes, nothing duplicated
    n_before = len(neo.statements)
    r2 = IngestionPipeline(neo4j_writer=Neo4jGraphWriter(neo), embedder_factory=EMBEDDER.get).run(
        IngestionOptions(excel_path=str(small_xlsx)))
    assert _counts() == c1
    assert r2["papers_changed"] == 0 and r2["papers_unchanged_skipped"] == 29
    assert r2["embeddings"]["embedded"] == 0
    assert not [c for c, _ in neo.statements[n_before:] if "UNWIND" in c]


def test_resume_after_graph_interruption(env, fake_models, small_xlsx, monkeypatch):
    from app.core.model_registry import EMBEDDER
    monkeypatch.setenv("INGESTION_BATCH_SIZE", "10")
    from app.core.config import get_settings
    get_settings.cache_clear()
    neo = FakeNeo4jClient(fail_on_call=2)
    r1 = IngestionPipeline(neo4j_writer=Neo4jGraphWriter(neo), embedder_factory=EMBEDDER.get).run(
        IngestionOptions(excel_path=str(small_xlsx)))
    assert any("simulated" in e for e in r1["pipeline_errors"])
    neo2 = FakeNeo4jClient()
    IngestionPipeline(neo4j_writer=Neo4jGraphWriter(neo2), embedder_factory=EMBEDDER.get).run(
        IngestionOptions(excel_path=str(small_xlsx)))
    written = {row["id"] for c, p in neo2.statements if "MERGE (n:Entity" in c for row in p["rows"]
               if row["id"].startswith("P") and len(row["id"]) == 13}
    assert 0 < len(written) < 29  # only the papers not yet in the graph


def test_neo4j_down_does_not_block_ingestion(env, fake_models, small_xlsx):
    from app.core.model_registry import EMBEDDER
    r = IngestionPipeline(neo4j_writer=None, embedder_factory=EMBEDDER.get).run(
        IngestionOptions(excel_path=str(small_xlsx)))
    assert r["graph"]["neo4j_written"] is False and r["database"]["relationships"] > 0


def test_embedding_failure_reported_not_hidden(env, small_xlsx):
    def boom():
        raise RuntimeError("model download blocked")
    r = IngestionPipeline(embedder_factory=boom).run(IngestionOptions(excel_path=str(small_xlsx)))
    assert r["embeddings"]["status"] == "failed" and "blocked" in r["embeddings"]["error"]


def test_changed_row_reingested_only(env, fake_models, small_xlsx, tmp_path):
    import openpyxl
    from app.core.model_registry import EMBEDDER
    IngestionPipeline(embedder_factory=EMBEDDER.get).run(IngestionOptions(excel_path=str(small_xlsx)))
    wb = openpyxl.load_workbook(small_xlsx)
    ws = wb["Sheet1"]
    ws.cell(row=3, column=12).value = str(ws.cell(row=3, column=12).value) + " Extra durability note 999 h."
    p = tmp_path / "edited.xlsx"
    wb.save(p)
    r = IngestionPipeline(embedder_factory=EMBEDDER.get).run(IngestionOptions(excel_path=str(p)))
    assert r["papers_changed"] == 1
    assert 0 < r["embeddings"]["embedded"] <= 20
