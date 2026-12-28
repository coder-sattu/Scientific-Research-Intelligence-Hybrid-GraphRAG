"""Write paper graphs to Neo4j (MERGE, batched) and to the SQLite mirror."""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.graph import cypher_queries as Q
from app.graph.constraints import ensure_schema
from app.graph.neo4j_client import Neo4jClient
from app.ingestion.relationship_extractor import PaperGraph
from app.models.paper import PaperEntity, Relation

log = logging.getLogger(__name__)
_MIRROR_SKIP = {"Paper", "Evidence", "Measurement"}  # own tables


def write_mirror(session: Session, graphs: list[PaperGraph]) -> None:
    pids = [g.paper_id for g in graphs]
    session.execute(delete(PaperEntity).where(PaperEntity.paper_id.in_(pids)))
    session.execute(delete(Relation).where(Relation.paper_id.in_(pids)))
    for g in graphs:
        for n in g.nodes:
            if n.label in _MIRROR_SKIP:
                continue
            props = dict(n.props)
            session.add(PaperEntity(
                paper_id=g.paper_id, entity_type=n.label, entity_id=n.id, name=str(props.get("name", n.id))[:500],
                normalized=str(props.get("normalized", ""))[:160], properties=props,
                section=props.get("section"), chunk_id=props.get("chunk_id"),
                source_text=props.get("source_text"), extraction_method=props.get("extraction_method", "rule"),
                confidence=float(props.get("confidence", 0.8) or 0.8),
            ))
        for r in g.rels:
            session.add(Relation(
                paper_id=g.paper_id, rel_type=r.type, source_type=r.src_label, source_id=r.src,
                target_type=r.tgt_label, target_id=r.tgt, properties=dict(r.props),
                chunk_id=r.props.get("chunk_id"), extraction_method=r.props.get("method", "rule") or "rule",
                confidence=float(r.props.get("confidence", 0.8) or 0.8),
            ))


class Neo4jGraphWriter:
    def __init__(self, client: Neo4jClient):
        self.c = client
        self._schema_done = False

    def ensure_schema(self) -> dict[str, int]:
        res = ensure_schema(self.c)
        self._schema_done = True
        return res

    def statements(self, graphs: list[PaperGraph]) -> list[tuple[str, dict[str, Any]]]:
        pids = [g.paper_id for g in graphs]
        stmts: list[tuple[str, dict[str, Any]]] = [
            (Q.DELETE_PAPER_OWNED, {"pids": pids}),
            (Q.DELETE_PAPER_RELS, {"pids": pids}),
            (Q.DELETE_SHARED_RELS, {"pids": pids}),
        ]
        by_label: dict[str, dict[str, dict]] = defaultdict(dict)
        for g in graphs:
            for n in g.nodes:
                by_label[n.label][n.id] = {"id": n.id, "props": {**n.props, "id": n.id}}
        # Paper first, then shared, then owned
        order = sorted(by_label, key=lambda lbl: (lbl != "Paper", lbl in ("Sample", "Measurement", "Evidence")))
        for lbl in order:
            rows = list(by_label[lbl].values())
            for i in range(0, len(rows), 500):
                stmts.append((Q.upsert_nodes(lbl), {"rows": rows[i:i + 500]}))
        by_rel: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
        for g in graphs:
            for r in g.rels:
                by_rel[(r.type, r.src_label, r.tgt_label)].append(
                    {"s": r.src, "t": r.tgt, "pid": g.paper_id, "props": r.props})
        for (rt, sl, tl), rows in by_rel.items():
            for i in range(0, len(rows), 1000):
                stmts.append((Q.upsert_rels(rt, sl, tl), {"rows": rows[i:i + 1000]}))
        return stmts

    def write(self, graphs: list[PaperGraph]) -> None:
        if not graphs:
            return
        if not self._schema_done:
            self.ensure_schema()
        self.c.write_tx(self.statements(graphs))

    def delete_orphans(self) -> int:
        rows = self.c.write(Q.DELETE_ORPHANS)
        return int(rows[0]["deleted"]) if rows else 0

    def delete_papers(self, pids: list[str]) -> None:
        self.c.write_tx([(Q.DELETE_PAPER_OWNED, {"pids": pids}), (Q.DELETE_PAPER_RELS, {"pids": pids}),
                         (Q.DELETE_SHARED_RELS, {"pids": pids}),
                         ("MATCH (p:Paper) WHERE p.id IN $pids DETACH DELETE p", {"pids": pids})])
