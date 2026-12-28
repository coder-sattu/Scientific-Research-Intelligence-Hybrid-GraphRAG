"""System hardware and health reporting."""
from __future__ import annotations

import time
from typing import Any

from sqlalchemy import text

from app.core.config import get_settings
from app.core.hardware import get_hardware_manager
from app.core.model_registry import models_status


def hardware_status() -> dict[str, Any]:
    hw = get_hardware_manager()
    st = hw.status()
    return {
        "requested_mode": st["requested_mode"],
        "active_mode": st["active_mode"],
        "use_gpu": st["use_gpu"],
        "cuda_available": st["cuda_available"],
        "device": st["device"],
        "device_name": st["device_name"],
        "device_index": st["device_index"],
        "device_count": st["device_count"],
        "cuda_version": st["cuda_version"],
        "torch_version": st["torch_version"],
        "torch_available": st["torch_available"],
        "gpu_memory_total_gb": st["gpu_memory_total_gb"],
        "gpu_memory_used_gb": st["gpu_memory_used_gb"],
        "gpu_memory_available_gb": st["gpu_memory_available_gb"],
        "gpu_memory_allocated_gb": st["gpu_memory_allocated_gb"],
        "gpu_memory_reserved_gb": st["gpu_memory_reserved_gb"],
        "gpu_memory_fraction": st["gpu_memory_fraction"],
        "embedding_batch_size": st["embedding_batch_size"],
        "rerank_batch_size": st["rerank_batch_size"],
        "mixed_precision": st["mixed_precision"],
        "fallback_active": st["fallback_active"],
        "fallback_reason": st["fallback_reason"],
        "cpu_threads": st["cpu_threads"],
        "dataloader_workers": st["dataloader_workers"],
        "models": models_status(),
        "source_of_truth": ".env (restart backend to apply changes)",
        "timestamp": time.time(),
    }


def system_health() -> dict[str, Any]:
    from app.graph.neo4j_client import get_neo4j
    from app.llm.gemini_client import get_gemini
    from app.models.database import get_engine
    from app.retrieval.hybrid_retriever import get_index

    s = get_settings()
    out: dict[str, Any] = {"backend": "ok"}
    try:
        with get_engine().connect() as c:
            c.execute(text("SELECT 1"))
        out["sqlite"] = {"status": "ok"}
    except Exception as exc:
        out["sqlite"] = {"status": "error", "error": str(exc)}
    neo = get_neo4j()
    ok = neo.available()
    out["neo4j"] = {"status": "ok" if ok else "unavailable", "uri": s.NEO4J_URI, "error": None if ok else neo.last_error,
                    "fallback": None if ok else "graph queries served from SQLite mirror"}
    out["gemini"] = {"status": "configured" if get_gemini().configured else "not_configured", **get_gemini().ping()}
    try:
        ist = get_index().status()
        out["faiss"] = {"status": "ok" if ist["faiss_vectors"] else "empty", "vectors": ist["faiss_vectors"],
                        "model": ist["faiss_meta"].get("model"), "model_mismatch": ist["faiss_meta"].get("model_mismatch", False)}
        out["bm25"] = {"status": "ok" if ist["bm25_ready"] else "empty", "chunks": ist["chunks"]}
    except Exception as exc:
        out["faiss"] = {"status": "error", "error": str(exc)}
    hw = get_hardware_manager().config
    out["hardware"] = {"requested_mode": hw.requested_mode, "active_mode": hw.active_mode, "device": hw.device,
                       "fallback_active": hw.fallback_active}
    out["models"] = models_status()
    out["status"] = "ok" if out["sqlite"]["status"] == "ok" else "degraded"
    return out
