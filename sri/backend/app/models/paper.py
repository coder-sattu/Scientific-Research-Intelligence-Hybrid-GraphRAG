"""Paper, chunk (evidence) and extracted-entity tables."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.database import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Paper(Base):
    __tablename__ = "papers"

    paper_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    sr_no: Mapped[str | None] = mapped_column(String(32))
    excel_row: Mapped[int] = mapped_column(Integer, index=True)
    title: Mapped[str] = mapped_column(Text)
    doi: Mapped[str | None] = mapped_column(String(256), index=True)
    doi_normalized: Mapped[str | None] = mapped_column(String(256), index=True)
    duplicate_doi: Mapped[bool] = mapped_column(Boolean, default=False)
    duplicate_group: Mapped[list | None] = mapped_column(JSON)  # sibling paper_ids
    layout: Mapped[str] = mapped_column(String(32))
    layout_confidence: Mapped[float] = mapped_column(Float, default=1.0)
    fields: Mapped[list] = mapped_column(JSON)  # [{section, source_column, text, empty}]
    raw_row: Mapped[dict] = mapped_column(JSON)  # header -> original value
    empty_fields: Mapped[list] = mapped_column(JSON, default=list)
    content_hash: Mapped[str] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, onupdate=utcnow)


class Chunk(Base):
    """Evidence chunk: a slice of one paper section."""
    __tablename__ = "chunks"

    chunk_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id", ondelete="CASCADE"), index=True)
    section: Mapped[str] = mapped_column(String(48), index=True)
    source_column: Mapped[str] = mapped_column(String(128))
    excel_row: Mapped[int] = mapped_column(Integer)
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    char_start: Mapped[int] = mapped_column(Integer)
    char_end: Mapped[int] = mapped_column(Integer)
    evidence_refs: Mapped[list] = mapped_column(JSON, default=list)  # [37], [38]
    locations: Mapped[list] = mapped_column(JSON, default=list)  # Fig. 5, p. 3
    content_hash: Mapped[str] = mapped_column(String(64))
    vector_id: Mapped[int | None] = mapped_column(Integer, unique=True)


class PaperEntity(Base):
    """Rule/LLM extracted entity mention (mirrors Neo4j nodes)."""
    __tablename__ = "paper_entities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id", ondelete="CASCADE"), index=True)
    entity_type: Mapped[str] = mapped_column(String(32), index=True)
    entity_id: Mapped[str] = mapped_column(String(160), index=True)
    name: Mapped[str] = mapped_column(Text)
    normalized: Mapped[str] = mapped_column(String(160), index=True)
    properties: Mapped[dict] = mapped_column(JSON, default=dict)
    section: Mapped[str | None] = mapped_column(String(48))
    chunk_id: Mapped[str | None] = mapped_column(String(40))
    source_text: Mapped[str | None] = mapped_column(Text)
    extraction_method: Mapped[str] = mapped_column(String(16), default="rule")
    confidence: Mapped[float] = mapped_column(Float, default=0.8)

    __table_args__ = (Index("ix_entity_type_norm", "entity_type", "normalized"),)


class Relation(Base):
    """Extracted relationship (mirrors Neo4j edges)."""
    __tablename__ = "relations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id", ondelete="CASCADE"), index=True)
    rel_type: Mapped[str] = mapped_column(String(40), index=True)
    source_type: Mapped[str] = mapped_column(String(32))
    source_id: Mapped[str] = mapped_column(String(160), index=True)
    target_type: Mapped[str] = mapped_column(String(32))
    target_id: Mapped[str] = mapped_column(String(160), index=True)
    properties: Mapped[dict] = mapped_column(JSON, default=dict)
    chunk_id: Mapped[str | None] = mapped_column(String(40))
    extraction_method: Mapped[str] = mapped_column(String(16), default="rule")
    confidence: Mapped[float] = mapped_column(Float, default=0.8)
