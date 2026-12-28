"""Cross-encoder reranking on the HardwareManager device."""
from __future__ import annotations

import logging
import math
from typing import Protocol, Sequence

from app.core.config import get_settings
from app.core.hardware import HardwareManager, get_hardware_manager

log = logging.getLogger(__name__)


class Reranker(Protocol):
    model_name: str
    device_str: str

    def score(self, query: str, passages: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, hw: HardwareManager | None = None):
        import torch  # noqa: PLC0415
        from sentence_transformers import CrossEncoder  # noqa: PLC0415

        s = get_settings()
        self.hw = hw or get_hardware_manager()
        self.model_name = s.RERANKER_MODEL
        self.device_str = self.hw.device
        log.info("Loading reranker %s on %s", self.model_name, self.device_str)
        self.model = CrossEncoder(self.model_name, device=self.device_str, max_length=s.RERANKER_MAX_LENGTH,
                                  cache_folder=s.MODEL_CACHE_DIR or None)
        self.model = self.hw.prepare_model(self.model)
        self.batch_size = self.hw.config.rerank_batch_size
        self._identity = torch.nn.Identity()

    def _batch(self, pairs: Sequence[tuple[str, str]], bs: int) -> list[float]:
        with self.hw.inference():
            scores = self.model.predict(list(pairs), batch_size=bs, show_progress_bar=False,
                                        activation_fn=self._identity, convert_to_numpy=True)
        return [float(x) for x in scores]

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Raw relevance logits (higher is better)."""
        pairs = [(query, p) for p in passages]
        return self.hw.run_batched(self._batch, pairs, self.batch_size)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))
