"""End-to-end ingestion pipeline (idempotent, checkpointed, resumable).

Stages per paper, each keyed by content hash in stage_checkpoints:
  store   -> papers + chunks in SQLite
  extract -> entities/relations mirror + measurements (rule / gemini / hybrid)
  graph   -> Neo4j MERGE
Then embed -> FAISS for any new/changed chunk.
Re-running with unchanged data does no work and creates no duplicates.
"""
from __future__ import annotations

import logging
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import delete, func, select

from app.core.config import Settings, get_settings
from app.ingestion.chunker import ChunkData, chunk_paper
from app.ingestion.entity_extractor import PaperExtraction, extract_paper
from app.ingestion.excel_loader import load_workbook
from app.ingestion.graph_builder import Neo4jGraphWriter, write_mirror
from app.ingestion.normalizer import PaperRecord, normalize_workbook, sha256_text
from app.ingestion.relationship_extractor import PaperGraph, build_paper_graph
from app.ingestion.validator import validate
from app.models.app_tables import IngestionRun, StageCheckpoint
from app.models.database import session_scope
from app.models.measurement import Measurement
from app.models.paper import Chunk, Paper, PaperEntity, Relation

log = logging.getLogger(__name__)
def _extractor_version() -> str:
    """Hash of extraction code: rule changes trigger re-extraction."""
    import hashlib
    import app.ingestion.entity_extractor as ee
    import app.ingestion.relationship_extractor as rx
    h = hashlib.sha1()
    for mod in (ee, rx):
        h.update(Path(mod.__file__).read_bytes())
    return "rule-" + h.hexdigest()[:10]


EXTRACTOR_VERSION = _extractor_version()


@dataclass
class IngestionOptions:
    excel_path: str | None = None
    extraction_strategy: str | None = None  # rule|gemini|hybrid
    skip_graph: bool = False
    skip_embeddings: bool = False
    prune_missing: bool = False
    force: bool = False


@dataclass
class Progress:
    stage: str = "pending"
    papers_total: int = 0
    stored: int = 0
    extracted: int = 0
    graphed: int = 0
    embed_total: int = 0
    embed_done: int = 0
    llm_calls: int = 0
    skipped_unchanged: int = 0
    errors: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _ckpt_get(s, stage: str, keys: list[str]) -> dict[str, str]:
    rows = s.execute(select(StageCheckpoint.key, StageCheckpoint.content_hash)
                     .where(StageCheckpoint.stage == stage, StageCheckpoint.key.in_(keys))).all()
    return dict(rows)


def _ckpt_set(s, stage: str, key: str, h: str) -> None:
    row = s.execute(select(StageCheckpoint).where(StageCheckpoint.stage == stage, StageCheckpoint.key == key)
                    ).scalar_one_or_none()
    if row is None:
        s.add(StageCheckpoint(stage=stage, key=key, content_hash=h))
    else:
        row.content_hash = h


class IngestionPipeline:
    def __init__(self, settings: Settings | None = None, *, neo4j_writer: Neo4jGraphWriter | None = None,
                 embedder_factory: Callable[[], Any] | None = None, gemini: Any = None,
                 on_progress: Callable[[Progress], None] | None = None):
        self.s = settings or get_settings()
        self.writer = neo4j_writer
        self.embedder_factory = embedder_factory
        self.gemini = gemini
        self.on_progress = on_progress or (lambda p: None)
        self.p = Progress()

    def _tick(self, stage: str | None = None) -> None:
        if stage:
            self.p.stage = stage
        self.on_progress(self.p)

    def run(self, opts: IngestionOptions) -> dict[str, Any]:
        t0 = time.perf_counter()
        strategy = opts.extraction_strategy or self.s.EXTRACTION_STRATEGY
        path = Path(opts.excel_path) if opts.excel_path else self.s.excel_path
        self._tick("loading")
        wb = load_workbook(path, self.s.EXCEL_SHEET_NAME)
        papers, cols = normalize_workbook(wb)
        report = validate(wb, papers, cols)
        if report["errors"]:
            raise ValueError("; ".join(report["errors"]))
        self.p.papers_total = len(papers)
        self._tick("storing")

        chunks_by_paper = {p.paper_id: chunk_paper(p, self.s.CHUNK_SIZE, self.s.CHUNK_OVERLAP) for p in papers}
        store_hash = {p.paper_id: sha256_text(p.content_hash, str(self.s.CHUNK_SIZE), str(self.s.CHUNK_OVERLAP),
                                              str(p.excel_row), p.sr_no or "", "|".join(p.duplicate_group))
                      for p in papers}
        extract_hash = {pid: sha256_text(h, EXTRACTOR_VERSION, strategy) for pid, h in store_hash.items()}

        changed_store = self._store(papers, chunks_by_paper, store_hash, opts.force)
        pruned = self._prune(papers, opts.prune_missing)

        # extraction + graph in batches
        self._tick("extracting")
        neo_ok, neo_err = self._neo_ready(opts)
        bs = self.s.INGESTION_BATCH_SIZE
        totals: Counter[str] = Counter()
        llm_stats: Counter[str] = Counter()
        for i in range(0, len(papers), bs):
            batch = papers[i:i + bs]
            with session_scope() as s:
                ex_ck = _ckpt_get(s, "extract", [p.paper_id for p in batch])
                gr_ck = _ckpt_get(s, "graph", [p.paper_id for p in batch])
            need_ex = [p for p in batch if opts.force or ex_ck.get(p.paper_id) != extract_hash[p.paper_id]]
            need_gr = [p for p in batch if neo_ok and (opts.force or gr_ck.get(p.paper_id) != extract_hash[p.paper_id])]
            todo = {p.paper_id: p for p in need_ex + need_gr}
            if not todo:
                self.p.extracted += len(batch)
                self.p.graphed += len(batch) if neo_ok else 0
                self.p.skipped_unchanged += len(batch)
                self._tick()
                continue
            graphs: dict[str, PaperGraph] = {}
            exts: dict[str, PaperExtraction] = {}
            for pid, paper in todo.items():
                px = extract_paper(paper, chunks_by_paper[pid])
                if strategy in ("gemini", "hybrid"):
                    llm_stats.update(self._llm(paper, px, chunks_by_paper[pid], strategy))
                exts[pid] = px
                graphs[pid] = build_paper_graph(paper, px, chunks_by_paper[pid])
            if need_ex:
                with session_scope() as s:
                    self._write_extraction(s, [exts[p.paper_id] for p in need_ex])
                    write_mirror(s, [graphs[p.paper_id] for p in need_ex])
                    for p in need_ex:
                        _ckpt_set(s, "extract", p.paper_id, extract_hash[p.paper_id])
            for g in graphs.values():
                totals["nodes"] += len(g.nodes)
                totals["relationships"] += len(g.rels)
            self.p.extracted += len(batch)
            if need_gr and self.writer is not None:
                try:
                    self.writer.write([graphs[p.paper_id] for p in need_gr])
                    with session_scope() as s:
                        for p in need_gr:
                            _ckpt_set(s, "graph", p.paper_id, extract_hash[p.paper_id])
                    self.p.graphed += len(batch)
                except Exception as exc:
                    neo_ok, neo_err = False, f"Neo4j write failed: {exc}"
                    self.p.errors.append(neo_err)
                    log.error(neo_err)
            elif neo_ok:
                self.p.graphed += len(batch)
            self._tick()
        orphans = 0
        if neo_ok and self.writer is not None and (pruned or changed_store):
            try:
                orphans = self.writer.delete_orphans()
            except Exception as exc:
                self.p.errors.append(f"orphan cleanup failed: {exc}")

        embed_res = self._embed(opts)
        db_stats = self._db_stats()
        report.update({
            "extraction_strategy": strategy,
            "extractor_version": EXTRACTOR_VERSION,
            "papers_changed": changed_store,
            "papers_pruned": pruned,
            "papers_unchanged_skipped": self.p.skipped_unchanged,
            "graph": {"neo4j_written": neo_ok and not opts.skip_graph, "neo4j_error": neo_err,
                      "orphans_deleted": orphans, "batch_payload_nodes": totals["nodes"],
                      "batch_payload_relationships": totals["relationships"]},
            "llm_extraction": dict(llm_stats),
            "embeddings": embed_res,
            "database": db_stats,
            "duration_seconds": round(time.perf_counter() - t0, 1),
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "pipeline_errors": list(self.p.errors),
        })
        self._tick("completed")
        return report

    # Stages
    def _store(self, papers: list[PaperRecord], chunks: dict[str, list[ChunkData]], hashes: dict[str, str],
               force: bool) -> int:
        changed = 0
        with session_scope() as s:
            ck = _ckpt_get(s, "store", [p.paper_id for p in papers])
            for p in papers:
                if not force and ck.get(p.paper_id) == hashes[p.paper_id] and s.get(Paper, p.paper_id) is not None:
                    self.p.stored += 1
                    continue
                changed += 1
                s.execute(delete(Chunk).where(Chunk.paper_id == p.paper_id))
                row = s.get(Paper, p.paper_id) or Paper(paper_id=p.paper_id)
                row.sr_no, row.excel_row, row.title, row.doi = p.sr_no, p.excel_row, p.title, p.doi
                row.doi_normalized, row.duplicate_doi, row.duplicate_group = p.doi_normalized, p.duplicate_doi, p.duplicate_group
                row.layout, row.layout_confidence = p.layout.layout, p.layout.confidence
                row.fields = [{"section": f.section, "source_column": f.source_column, "text": f.text} for f in p.fields]
                row.raw_row, row.empty_fields, row.content_hash = p.raw_row, p.empty_fields, p.content_hash
                s.merge(row)
                s.flush()
                for c in chunks[p.paper_id]:
                    s.add(Chunk(chunk_id=c.chunk_id, paper_id=c.paper_id, section=c.section,
                                source_column=c.source_column, excel_row=c.excel_row, chunk_index=c.chunk_index,
                                text=c.text, char_start=c.char_start, char_end=c.char_end,
                                evidence_refs=c.evidence_refs, locations=c.locations, content_hash=c.content_hash))
                _ckpt_set(s, "store", p.paper_id, hashes[p.paper_id])
                self.p.stored += 1
        self._tick()
        return changed

    def _prune(self, papers: list[PaperRecord], prune: bool) -> list[str]:
        live = {p.paper_id for p in papers}
        with session_scope() as s:
            existing = set(s.scalars(select(Paper.paper_id)))
            stale = sorted(existing - live)
            if stale and prune:
                for model in (Chunk, PaperEntity, Relation, Measurement):
                    s.execute(delete(model).where(model.paper_id.in_(stale)))
                s.execute(delete(StageCheckpoint).where(StageCheckpoint.key.in_(stale)))
                s.execute(delete(Paper).where(Paper.paper_id.in_(stale)))
        if stale and prune and self.writer is not None:
            try:
                self.writer.delete_papers(stale)
            except Exception as exc:
                self.p.errors.append(f"Neo4j prune failed: {exc}")
        if stale and not prune:
            self.p.errors.append(f"{len(stale)} paper(s) in the database are not in this workbook; "
                                 "re-run with prune_missing=true to remove them")
        return stale if prune else []

    def _neo_ready(self, opts: IngestionOptions) -> tuple[bool, str | None]:
        if opts.skip_graph:
            return False, "skipped by option"
        if self.writer is None:
            return False, "Neo4j writer not configured"
        try:
            if not self.writer.c.available(max_age=0):
                return False, f"Neo4j unavailable: {self.writer.c.last_error}"
            self.writer.ensure_schema()
            return True, None
        except Exception as exc:
            return False, f"Neo4j unavailable: {exc}"

    def _llm(self, paper: PaperRecord, px: PaperExtraction, chunks: list[ChunkData], strategy: str) -> Counter:
        from app.ingestion.llm_extraction import llm_extract, needs_llm
        c: Counter[str] = Counter()
        if self.gemini is None or not self.gemini.configured:
            c["skipped_not_configured"] += 1
            return c
        if strategy == "hybrid" and not needs_llm(px, paper):
            return c
        try:
            res = llm_extract(paper, px, chunks, self.gemini)
            c.update(res)
            c["papers"] += 1
            self.p.llm_calls += 1
        except Exception as exc:
            c["errors"] += 1
            self.p.errors.append(f"Gemini extraction failed for row {paper.excel_row}: {exc}")
        return c

    def _write_extraction(self, s, exts: list[PaperExtraction]) -> None:
        pids = [x.paper_id for x in exts]
        s.execute(delete(Measurement).where(Measurement.paper_id.in_(pids)))
        seen: set[str] = set()
        for px in exts:
            for m in px.measurements:
                if m.measurement_id in seen:
                    continue
                seen.add(m.measurement_id)
                s.add(Measurement(**{k: getattr(m, k) for k in (
                    "measurement_id", "paper_id", "sample_label", "sample_id", "measurement_type", "reaction",
                    "value", "value_text", "unit", "current_density", "current_density_unit", "electrolyte", "ph",
                    "temperature", "reference_electrode", "ir_compensation", "method", "condition_source",
                    "evidence_refs", "locations", "source_text", "section", "source_column", "excel_row",
                    "chunk_id", "extraction_method", "confidence")}))

    def _embed(self, opts: IngestionOptions) -> dict[str, Any]:
        if opts.skip_embeddings:
            return {"status": "skipped"}
        if self.embedder_factory is None:
            return {"status": "skipped", "reason": "no embedder configured"}
        self._tick("embedding")
        try:
            embedder = self.embedder_factory()
        except Exception as exc:
            msg = f"Embedding model could not be loaded: {exc}"
            self.p.errors.append(msg)
            return {"status": "failed", "error": msg}
        from app.ingestion.embedding_builder import build_embeddings, open_vector_store

        store = open_vector_store()

        def prog(done: int, total: int) -> None:
            self.p.embed_done, self.p.embed_total = done, total
            self._tick()

        try:
            res = build_embeddings(store, embedder, progress=prog)
            res["status"] = "completed"
            return res
        except Exception as exc:
            msg = f"Embedding failed: {exc}"
            self.p.errors.append(msg)
            log.exception(msg)
            return {"status": "failed", "error": msg, "index_size": store.size}

    def _db_stats(self) -> dict[str, Any]:
        with session_scope() as s:
            return {
                "papers": s.scalar(select(func.count()).select_from(Paper)),
                "chunks": s.scalar(select(func.count()).select_from(Chunk)),
                "entities_distinct": s.scalar(select(func.count(func.distinct(PaperEntity.entity_id)))),
                "entity_mentions": s.scalar(select(func.count()).select_from(PaperEntity)),
                "relationships": s.scalar(select(func.count()).select_from(Relation)),
                "measurements": s.scalar(select(func.count()).select_from(Measurement)),
                "measurements_by_type": dict(s.execute(select(Measurement.measurement_type, func.count())
                                                       .group_by(Measurement.measurement_type)).all()),
                "entities_by_type": dict(s.execute(select(PaperEntity.entity_type,
                                                          func.count(func.distinct(PaperEntity.entity_id)))
                                                   .group_by(PaperEntity.entity_type)).all()),
            }


def new_run_id() -> str:
    return "run_" + uuid.uuid4().hex[:12]


def mark_interrupted_runs() -> int:
    """Startup: runs left 'running' were interrupted (checkpoints allow resume)."""
    with session_scope() as s:
        rows = s.execute(select(IngestionRun).where(IngestionRun.status == "running")).scalars().all()
        for r in rows:
            r.status = "interrupted"
            r.finished_at = datetime.now(timezone.utc)
            r.errors = [*(r.errors or []), "Backend stopped during ingestion; re-run to resume from checkpoints."]
        return len(rows)
