"""Structured scientific measurements extracted from source text."""
from __future__ import annotations

from sqlalchemy import JSON, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.database import Base


class Measurement(Base):
    __tablename__ = "measurements"

    measurement_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.paper_id", ondelete="CASCADE"), index=True)
    sample_label: Mapped[str | None] = mapped_column(String(160), index=True)
    sample_id: Mapped[str | None] = mapped_column(String(160))
    measurement_type: Mapped[str] = mapped_column(String(40), index=True)
    reaction: Mapped[str | None] = mapped_column(String(16))  # OER/HER/overall
    value: Mapped[float] = mapped_column(Float)
    value_text: Mapped[str] = mapped_column(String(64))
    unit: Mapped[str] = mapped_column(String(32))
    current_density: Mapped[float | None] = mapped_column(Float)
    current_density_unit: Mapped[str | None] = mapped_column(String(32))
    electrolyte: Mapped[str | None] = mapped_column(String(64), index=True)
    ph: Mapped[str | None] = mapped_column(String(32))
    temperature: Mapped[str | None] = mapped_column(String(32))
    reference_electrode: Mapped[str | None] = mapped_column(String(48))
    ir_compensation: Mapped[str | None] = mapped_column(String(64))
    method: Mapped[str | None] = mapped_column(String(64))
    condition_source: Mapped[dict] = mapped_column(JSON, default=dict)  # field -> where found
    evidence_refs: Mapped[list] = mapped_column(JSON, default=list)
    locations: Mapped[list] = mapped_column(JSON, default=list)
    source_text: Mapped[str] = mapped_column(Text)
    section: Mapped[str] = mapped_column(String(48))
    source_column: Mapped[str] = mapped_column(String(128))
    excel_row: Mapped[int] = mapped_column(Integer)
    chunk_id: Mapped[str | None] = mapped_column(String(40))
    extraction_method: Mapped[str] = mapped_column(String(16), default="rule")
    confidence: Mapped[float] = mapped_column(Float, default=0.8)

    __table_args__ = (Index("ix_meas_type_cd", "measurement_type", "current_density"),)
