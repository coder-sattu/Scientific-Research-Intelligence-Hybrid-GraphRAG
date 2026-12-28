"""Incremental embedding of chunks into FAISS with periodic atomic saves."""
from __future__ import annotations

import logging
import time
from typing import Callable

from sqlalchemy import select

from app.core.config import get_settings
from app.ingestion.chunker import ChunkData
from app.models.database import session_scope
from app.models.paper import Chunk, Paper
from app.retrieval.embedder import Embedder
from app.retrieval.vector_store import VectorStore

log = logging.getLogger(__name__)


def embedding_text(c: Chunk | ChunkData, title: str, doi: str | None) -> str:
    from app.ingestion.sections import label
    return f"Paper: {title}\nDOI: {doi or 'n/a'}\nSection: {label(c.section)}\n{c.text}"


def build_embeddings(store: VectorStore, embedder: Embedder,
                     progress: Callable[[int, int], None] | None = None,
                     save_every: int = 512) -> dict:
    """Embed new/changed chunks; drop vectors of deleted chunks."""
    t0 = time.perf_counter()
    with session_scope() as s:
        rows = s.execute(select(Chunk, Paper.title, Paper.doi).join(Paper, Paper.paper_id == Chunk.paper_id)).all()
        todo = [(c.chunk_id, c.content_hash, embedding_text(c, t, d)) for c, t, d in rows
                if store.needs_embedding(c.chunk_id, c.content_hash)]
        live = {c.chunk_id for c, _, _ in rows}
    stale = [cid for cid in list(store.hashes) if cid not in live]
    removed = store.remove(stale) if stale else 0
    total = len(todo)
    done = 0
    step = max(save_every, 1)
    for i in range(0, total, step):
        part = todo[i:i + step]
        vecs = embedder.encode([t for _, _, t in part])
        store.upsert([c for c, _, _ in part], vecs, [h for _, h, _ in part])
        done += len(part)
        store.save({"embedder_device": getattr(embedder, "device_str", None)})  # checkpoint
        if progress:
            progress(done, total)
    if removed and not total:
        store.save({"embedder_device": getattr(embedder, "device_str", None)})
    return {"embedded": done, "removed": removed, "index_size": store.size,
            "seconds": round(time.perf_counter() - t0, 1), "device": getattr(embedder, "device_str", None)}


def open_vector_store(dim: int | None = None) -> VectorStore:
    s = get_settings()
    vs = VectorStore(s.faiss_dir, s.EMBEDDING_MODEL, dim)
    vs.load()
    return vs
