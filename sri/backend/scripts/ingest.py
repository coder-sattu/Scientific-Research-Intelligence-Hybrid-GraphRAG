"""Run ingestion from the command line.

    python -m scripts.ingest                      # default workbook, rule extraction
    python -m scripts.ingest --strategy hybrid    # Gemini only where rules found nothing
    python -m scripts.ingest --skip-embeddings    # SQLite + graph only
    python -m scripts.ingest --force              # rebuild everything
"""
from __future__ import annotations

import argparse
import json

from app.core.hardware import get_hardware_manager
from app.core.logging import setup_logging
from app.ingestion.ingestion_service import IngestionOptions
from app.models.database import init_db
from app.services.ingestion_service import run_sync


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file")
    ap.add_argument("--strategy", choices=["rule", "gemini", "hybrid"])
    ap.add_argument("--skip-graph", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true")
    ap.add_argument("--prune-missing", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    setup_logging("INFO", json_output=False)
    hw = get_hardware_manager().config
    print(f"Hardware: requested={hw.requested_mode} active={hw.active_mode} device={hw.device} "
          f"({hw.device_name}) embed_bs={hw.embedding_batch_size} fallback={hw.fallback_active}")
    init_db()
    res = run_sync(IngestionOptions(excel_path=a.file, extraction_strategy=a.strategy, skip_graph=a.skip_graph,
                                    skip_embeddings=a.skip_embeddings, prune_missing=a.prune_missing, force=a.force))
    from app.services.ingestion_service import run_report
    full = run_report(res.get("run_id")) or {}
    rep = full.get("report") or {}
    print(json.dumps({"run_id": res.get("run_id"), "status": res.get("status"), "errors": res.get("errors"),
                      "rows_detected": rep.get("rows_detected"), "unique_doi": rep.get("unique_doi"),
                      "layouts": rep.get("layouts"), "warnings": rep.get("warnings"), "graph": rep.get("graph"),
                      "embeddings": rep.get("embeddings"), "database": rep.get("database"),
                      "duration_seconds": rep.get("duration_seconds")}, indent=2, default=str))


if __name__ == "__main__":
    main()
