"""Request models (responses are typed dicts documented in OpenAPI examples)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: str | None = Field(default=None, max_length=40)


class IngestionStart(BaseModel):
    file_id: str | None = Field(default=None, description="Uploaded workbook id; default = EXCEL_FILE_PATH")
    promote_upload: bool = Field(default=False, description="Copy the uploaded file over EXCEL_FILE_PATH first")
    extraction_strategy: Literal["rule", "gemini", "hybrid"] | None = None
    skip_graph: bool = False
    skip_embeddings: bool = False
    prune_missing: bool = False
    force: bool = False


class GraphQuery(BaseModel):
    query_name: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    cypher: str | None = Field(default=None, description="Read-only Cypher; only if ALLOW_RAW_CYPHER=true")
    limit: int = Field(default=100, ge=1, le=1000)


class HybridSearch(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    strategies: list[Literal["vector", "keyword", "graph", "measurement"]] | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    rerank: bool = True


class EvalRun(BaseModel):
    configs: list[Literal["A_bm25", "B_vector", "C_vector_bm25", "D_graph", "E_hybrid", "F_bm25_graph"]] | None = None
    with_answers: bool = False
    limit: int | None = Field(default=None, ge=1, le=1000)
