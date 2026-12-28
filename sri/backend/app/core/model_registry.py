"""Single-instance loading of local ML models (no duplicate copies)."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

log = logging.getLogger(__name__)


class ModelSlot:
    def __init__(self, name: str, loader: Callable[[], Any]):
        self.name = name
        self._loader = loader
        self._obj: Any = None
        self._lock = threading.Lock()
        self.status: dict[str, Any] = {"loaded": False, "error": None, "load_seconds": None, "device": None}
        self._failed_at: float | None = None
        self.retry_after = 120.0  # seconds

    def get(self) -> Any:
        if self._obj is not None:
            return self._obj
        if self._failed_at and time.monotonic() - self._failed_at < self.retry_after:
            raise RuntimeError(f"{self.name} unavailable (cached failure): {self.status['error']}")
        with self._lock:
            if self._obj is None:
                t = time.perf_counter()
                try:
                    self._obj = self._loader()
                    self.status.update(loaded=True, error=None, load_seconds=round(time.perf_counter() - t, 2),
                                       device=getattr(self._obj, "device_str", None))
                    log.info("Loaded model %s in %.1fs", self.name, time.perf_counter() - t)
                except Exception as exc:
                    self.status.update(loaded=False, error=f"{type(exc).__name__}: {str(exc)[:300]}")
                    self._failed_at = time.monotonic()
                    log.error("Failed to load model %s: %s", self.name, exc)
                    raise
        return self._obj

    def set(self, obj: Any) -> None:
        """Inject an instance (tests)."""
        with self._lock:
            self._obj = obj
            self._failed_at = None
            self.status.update(loaded=obj is not None, error=None, device=getattr(obj, "device_str", None))

    @property
    def loaded(self) -> bool:
        return self._obj is not None


def _load_embedder():
    from app.retrieval.embedder import BGEEmbedder
    return BGEEmbedder()


def _load_reranker():
    from app.retrieval.reranker import CrossEncoderReranker
    return CrossEncoderReranker()


EMBEDDER = ModelSlot("embedder", _load_embedder)
RERANKER = ModelSlot("reranker", _load_reranker)


def models_status() -> dict[str, Any]:
    return {"embedder": dict(EMBEDDER.status), "reranker": dict(RERANKER.status)}
