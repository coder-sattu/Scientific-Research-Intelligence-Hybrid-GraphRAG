"""Pydantic DTOs for evidence passed through retrieval and answering."""
from __future__ import annotations

from pydantic import BaseModel, Field


class EvidenceChunk(BaseModel):
    chunk_id: str
    paper_id: str
    title: str
    doi: str | None
    section: str
    section_label: str
    source_column: str
    excel_row: int
    text: str
    evidence_refs: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    scores: dict[str, float] = Field(default_factory=dict)
    sources: list[str] = Field(default_factory=list)  # vector/bm25/graph/measurement
    graph_paths: list[str] = Field(default_factory=list)
    rerank_score: float | None = None
    fused_score: float = 0.0
