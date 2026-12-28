"""FAISS (CPU) vector index with stable ids and crash-safe persistence.

One file (index.npz) holds index bytes + metadata; writes go to a temp
file then os.replace, so an interrupted run never leaves a corrupt index.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np

log = logging.getLogger(__name__)
INDEX_FILE = "index.npz"


def vector_id(chunk_id: str) -> int:
    return int(hashlib.sha1(chunk_id.encode()).hexdigest()[:15], 16)


class VectorStore:
    def __init__(self, directory: Path, model_name: str, dim: int | None = None):
        self.dir = Path(directory)
        self.model_name = model_name
        self.dim = dim
        self.index: faiss.Index | None = None
        self.id_to_chunk: dict[int, str] = {}
        self.hashes: dict[str, str] = {}
        self.meta: dict = {}
        self._lock = threading.RLock()

    # Persistence
    @property
    def path(self) -> Path:
        return self.dir / INDEX_FILE

    def load(self) -> bool:
        with self._lock:
            if not self.path.exists():
                return False
            try:
                data = np.load(self.path, allow_pickle=False)
                meta = json.loads(str(data["meta"]))
                if meta.get("model") != self.model_name:
                    log.warning("FAISS index built with %s, configured %s: rebuild required",
                                meta.get("model"), self.model_name)
                    self.meta = {**meta, "model_mismatch": True}
                    return False
                self.index = faiss.deserialize_index(data["index"])
                self.dim = int(meta["dim"])
                self.id_to_chunk = {int(k): v for k, v in meta["ids"].items()}
                self.hashes = meta.get("hashes", {})
                self.meta = meta
                return True
            except Exception as exc:
                log.error("Failed to load FAISS index %s: %s", self.path, exc)
                return False

    def save(self, extra: dict | None = None) -> None:
        with self._lock:
            if self.index is None:
                return
            self.dir.mkdir(parents=True, exist_ok=True)
            meta = {"model": self.model_name, "dim": self.dim, "count": int(self.index.ntotal),
                    "ids": {str(k): v for k, v in self.id_to_chunk.items()}, "hashes": self.hashes,
                    **(extra or {})}
            buf = faiss.serialize_index(self.index)
            fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".index-", suffix=".npz")
            os.close(fd)
            try:
                with open(tmp, "wb") as f:
                    np.savez(f, index=buf, meta=np.array(json.dumps(meta)))
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.path)
            finally:
                if os.path.exists(tmp):
                    os.remove(tmp)
            self.meta = meta

    # Mutation
    def _ensure(self, dim: int) -> None:
        if self.index is None:
            self.dim = dim
            self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        elif dim != self.dim:
            raise ValueError(f"Embedding dim {dim} != index dim {self.dim}")

    def upsert(self, chunk_ids: list[str], vectors: np.ndarray, hashes: list[str]) -> None:
        if not chunk_ids:
            return
        with self._lock:
            self._ensure(int(vectors.shape[1]))
            ids = np.array([vector_id(c) for c in chunk_ids], dtype=np.int64)
            self.index.remove_ids(ids)
            self.index.add_with_ids(np.ascontiguousarray(vectors, dtype=np.float32), ids)
            for i, c, h in zip(ids.tolist(), chunk_ids, hashes):
                self.id_to_chunk[i] = c
                self.hashes[c] = h

    def remove(self, chunk_ids: Iterable[str]) -> int:
        with self._lock:
            ids = [vector_id(c) for c in chunk_ids]
            if self.index is None or not ids:
                return 0
            n = int(self.index.remove_ids(np.array(ids, dtype=np.int64)))
            for i, c in zip(ids, chunk_ids):
                self.id_to_chunk.pop(i, None)
                self.hashes.pop(c, None)
            return n

    def needs_embedding(self, chunk_id: str, content_hash: str) -> bool:
        return self.hashes.get(chunk_id) != content_hash

    # Query
    @property
    def size(self) -> int:
        return int(self.index.ntotal) if self.index is not None else 0

    def search(self, query_vec: np.ndarray, k: int, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        with self._lock:
            if self.index is None or self.size == 0:
                return []
            kk = min(self.size, k * 5 if allowed else k)
            scores, ids = self.index.search(np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32), kk)
            out = []
            for s, i in zip(scores[0].tolist(), ids[0].tolist()):
                if i < 0:
                    continue
                c = self.id_to_chunk.get(i)
                if c is None or (allowed is not None and c not in allowed):
                    continue
                out.append((c, float(s)))
                if len(out) >= k:
                    break
            return out
