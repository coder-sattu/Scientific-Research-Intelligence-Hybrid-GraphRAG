"""Create Neo4j constraints and indexes (idempotent)."""
from __future__ import annotations

import logging

from app.graph.neo4j_client import Neo4jClient
from app.graph.schema import CONSTRAINTS, INDEXES

log = logging.getLogger(__name__)


def ensure_schema(client: Neo4jClient) -> dict[str, int]:
    ok = failed = 0
    for stmt in CONSTRAINTS + INDEXES:
        try:
            client.write(stmt)
            ok += 1
        except Exception as exc:
            failed += 1
            log.warning("Schema statement failed: %s (%s)", stmt[:80], exc)
    return {"applied": ok, "failed": failed}
