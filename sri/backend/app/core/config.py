"""Central application settings (read once from .env)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # App
    APP_NAME: str = "Scientific-Research-Intelligence"
    APP_ENV: Literal["development", "test", "production"] = "development"
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"

    # Gemini
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = ""
    GEMINI_TEMPERATURE: float = Field(0.1, ge=0.0, le=2.0)
    GEMINI_MAX_OUTPUT_TOKENS: int | None = None
    GEMINI_TIMEOUT_SECONDS: int = Field(60, ge=5, le=600)
    GEMINI_MAX_RETRIES: int = Field(4, ge=0, le=10)

    # Neo4j
    NEO4J_URI: str = "bolt://localhost:7687"
    NEO4J_USERNAME: str = "neo4j"
    NEO4J_PASSWORD: str = ""
    NEO4J_DATABASE: str = "neo4j"

    # SQLite
    DATABASE_URL: str = "sqlite:///./storage/app.db"

    # Excel
    EXCEL_FILE_PATH: str = "./data/DATASET-1_with_DOI.xlsx"
    EXCEL_SHEET_NAME: str = "Sheet1"

    # Embeddings / reranking
    EMBEDDING_MODEL: str = "BAAI/bge-m3"
    EMBEDDING_MAX_SEQ_LENGTH: int = Field(1024, ge=128, le=8192)
    RERANKER_MODEL: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_MAX_LENGTH: int = Field(512, ge=128, le=8192)
    FAISS_INDEX_PATH: str = "./storage/faiss"
    MODEL_CACHE_DIR: str = ""

    # Hardware
    USE_GPU: bool = False
    GPU_FALLBACK_TO_CPU: bool = True
    CUDA_DEVICE_INDEX: int = Field(0, ge=0)
    GPU_EMBEDDING_BATCH_SIZE: int = Field(32, ge=1, le=1024)
    CPU_EMBEDDING_BATCH_SIZE: int = Field(4, ge=1, le=1024)
    GPU_RERANK_BATCH_SIZE: int = Field(32, ge=1, le=1024)
    CPU_RERANK_BATCH_SIZE: int = Field(4, ge=1, le=1024)
    GPU_MAX_MEMORY_FRACTION: float = Field(0.85, gt=0.0, le=1.0)
    GPU_USE_FP16: bool = True
    CPU_NUM_THREADS: int = Field(0, ge=0)
    DATALOADER_WORKERS: int = Field(0, ge=0)

    # Chunking
    CHUNK_SIZE: int = Field(1000, ge=200, le=8000)
    CHUNK_OVERLAP: int = Field(150, ge=0, le=2000)

    # Retrieval
    RETRIEVAL_TOP_K: int = Field(20, ge=1, le=200)
    RERANK_TOP_K: int = Field(8, ge=1, le=100)
    MAX_CONTEXT_TOKENS: int = Field(12000, ge=1000, le=200000)
    RRF_K: int = Field(60, ge=1)
    MIN_RERANK_SCORE: float = -6.0
    MAX_AGENT_ITERATIONS: int = Field(2, ge=1, le=5)

    PRELOAD_MODELS: bool = False

    # Ingestion
    EXTRACTION_STRATEGY: Literal["rule", "gemini", "hybrid"] = "rule"
    INGESTION_BATCH_SIZE: int = Field(25, ge=1, le=500)

    # Security
    ADMIN_API_TOKEN: str = ""
    ALLOW_RAW_CYPHER: bool = False
    MAX_UPLOAD_MB: int = Field(50, ge=1, le=500)

    # Frontend
    FRONTEND_URL: str = "http://localhost:5173"

    @field_validator("GEMINI_MAX_OUTPUT_TOKENS", mode="before")
    @classmethod
    def _empty_int(cls, v):
        if v is None or (isinstance(v, str) and v.strip() == ""):
            return None
        return v

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        return self

    # Resolved paths
    def resolve(self, p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else (BACKEND_DIR / path).resolve()

    @property
    def excel_path(self) -> Path:
        return self.resolve(self.EXCEL_FILE_PATH)

    @property
    def faiss_dir(self) -> Path:
        return self.resolve(self.FAISS_INDEX_PATH)

    @property
    def sqlite_url(self) -> str:
        url = self.DATABASE_URL
        prefix = "sqlite:///"
        if url.startswith(prefix) and not url.startswith("sqlite:////"):
            rel = url[len(prefix):]
            if rel != ":memory:":
                return prefix + str(self.resolve(rel))
        return url

    @property
    def gemini_configured(self) -> bool:
        return bool(self.GEMINI_API_KEY.strip() and self.GEMINI_MODEL.strip())

    @property
    def neo4j_configured(self) -> bool:
        return bool(self.NEO4J_URI and self.NEO4J_PASSWORD)


@lru_cache
def get_settings() -> Settings:
    return Settings()
