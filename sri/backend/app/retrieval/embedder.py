"""Local BGE-M3 dense embeddings on the device chosen by HardwareManager."""
from __future__ import annotations

import logging
from typing import Protocol, Sequence

import numpy as np

from app.core.config import get_settings
from app.core.hardware import HardwareManager, get_hardware_manager

log = logging.getLogger(__name__)


class Embedder(Protocol):
    model_name: str
    dim: int
    device_str: str

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray: ...


class BGEEmbedder:
    """SentenceTransformer wrapper; device and batch size from .env via HardwareManager."""

    def __init__(self, hw: HardwareManager | None = None):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        s = get_settings()
        self.hw = hw or get_hardware_manager()
        self.model_name = s.EMBEDDING_MODEL
        self.device_str = self.hw.device
        log.info("Loading embedding model %s on %s", self.model_name, self.device_str)
        self.model = SentenceTransformer(
            self.model_name, device=self.device_str, cache_folder=s.MODEL_CACHE_DIR or None,
        )
        self.model.max_seq_length = s.EMBEDDING_MAX_SEQ_LENGTH
        self.model = self.hw.prepare_model(self.model)  # explicit device + fp16
        self.dim = int(self.model.get_sentence_embedding_dimension())
        self.batch_size = self.hw.config.embedding_batch_size

    def _encode_batch(self, batch: Sequence[str], bs: int) -> list[np.ndarray]:
        with self.hw.inference():
            vecs = self.model.encode(
                list(batch), batch_size=bs, device=self.device_str, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
        return list(np.asarray(vecs, dtype=np.float32))

    def encode(self, texts: Sequence[str], is_query: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = self.hw.run_batched(self._encode_batch, list(texts), self.batch_size)
        return np.vstack(out).astype(np.float32)
