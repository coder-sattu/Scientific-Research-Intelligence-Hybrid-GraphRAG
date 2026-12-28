"""Graph store facade: Neo4j (primary) with a SQLite mirror fallback.

The SQLite mirror holds exactly the same nodes/edges written during
ingestion. It is used only when Neo4j is unreachable, and every
response reports which backend answered.
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any

from sqlalchemy import func, or_, select

from app.graph import cypher_queries as Q
from app.graph.neo4j_client import Neo4jClient, get_neo4j
from app.ingestion.normalizer import compact_key
from app.models.database import session_scope
from app.models.measurement import Measurement
from app.models.paper import Chunk, Paper, PaperEntity, Relation

log = logging.getLogger(__name__)
NAMED_QUERIES = list(Q.NAMED.keys())
NAMED_QUERY_PARAMS: dict[str, list[str]] = {
    "papers_reporting_material": ["formula"],
    "catalysts_by_synthesis": ["method"],
    "samples_with_nickel_sulfide": [],
    "oer_at_current_density": ["current_density", "unit"],
    "samples_in_electrolyte": ["electrolyte"],
    "papers_comparing_modified_unmodified": [],
    "materials_with_durability": [],
    "materials_and_methods": [],
    "papers_reporting_phase": ["formula", "crystal_system"],
}


def _neo_node(n: Any) -> dict[str, Any]:
    return dict(n) if n is not None else {}


class Neo4jGraphStore:
    backend = "neo4j"

    def __init__(self, client: Neo4jClient | None = None):
        self.c = client or get_neo4j()

    def available(self) -> bool:
        return self.c.available()

    def stats(self) -> dict[str, Any]:
        nodes = {r["label"]: r["count"] for r in self.c.read(Q.STATS_NODES)}
        rels = {r["type"]: r["count"] for r in self.c.read(Q.STATS_RELS)}
        return {"backend": self.backend, "nodes": nodes, "relationships": rels,
                "total_nodes": sum(nodes.values()), "total_relationships": sum(rels.values())}

    def search(self, q: str, labels: list[str] | None, limit: int = 20) -> list[dict[str, Any]]:
        out = self.c.read(Q.SEARCH_EXACT, keys=[compact_key(q), q], labels=labels, limit=limit)
        term = re.sub(r'[+\-&|!(){}\[\]^"~*?:\\/]', " ", q).strip()
        if term:
            try:
                out += self.c.read(Q.SEARCH_FT, q=" AND ".join(f"{t}*" for t in term.split()), labels=labels, limit=limit)
            except Exception as exc:
                log.warning("fulltext search failed: %s", exc)
        seen, res = set(), []
        for r in out:
            if r["id"] not in seen:
                seen.add(r["id"])
                res.append(r)
        return res[:limit]

    def explore(self, entity_id: str, limit: int = 50, rel_types: list[str] | None = None,
                labels: list[str] | None = None) -> dict[str, Any] | None:
        rows = self.c.read(Q.EXPLORE, id=entity_id, limit=limit, types=rel_types, labels=labels)
        if not rows:
            return None
        r = rows[0]
        node = _neo_node(r["node"])
        edges = []
        for e in r["edges"] or []:
            if not e:
                continue
            other = _neo_node(e["other"])
            edges.append({"type": e["rel"], "direction": "out" if e["out"] else "in", "props": e["rel_props"],
                          "node": {"id": other.get("id"), "label": e["other_label"], "name": other.get("name"),
                                   "props": other}})
        return {"backend": self.backend, "node": {"id": node.get("id"), "label": r["node_label"],
                                                  "name": node.get("name"), "props": node}, "edges": edges}

    def papers_for_nodes(self, ids: list[str], limit: int = 500) -> list[dict[str, Any]]:
        return self.c.read(Q.PAPERS_FOR_NODES, ids=ids, limit=limit) if ids else []

    def samples_with_relations(self, types: list[str], limit: int = 200) -> list[dict[str, Any]]:
        return self.c.read(Q.SAMPLES_WITH_RELS, types=types, limit=limit)

    def named_query(self, name: str, params: dict[str, Any], limit: int = 100) -> list[dict[str, Any]]:
        if name not in Q.NAMED:
            raise KeyError(name)
        p = _named_params(name, params)
        return self.c.read(Q.NAMED[name], limit=limit, **p)

    def raw_read(self, cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self.c.read(cypher, **params)


def _named_params(name: str, params: dict[str, Any]) -> dict[str, Any]:
    p = {k: params.get(k) for k in NAMED_QUERY_PARAMS[name]}
    if name == "oer_at_current_density":
        p["current_density"] = float(p.get("current_density") or 10)
        p["unit"] = p.get("unit") or "mA cm-2"
    if name == "samples_in_electrolyte":
        p["electrolyte_key"] = compact_key(str(p.pop("electrolyte") or "1 M KOH"))
    if name == "papers_reporting_material" or name == "papers_reporting_phase":
        from app.ingestion.entity_extractor import ascii_formula
        p["formula"] = ascii_formula(str(p.get("formula") or "")).replace(" ", "")
    if name == "papers_reporting_phase":
        p["crystal_system"] = (p.get("crystal_system") or None)
        p["crystal_system"] = p["crystal_system"].lower() if p["crystal_system"] else None
    if name == "catalysts_by_synthesis":
        p["method"] = str(p.get("method") or "hydrothermal")
    return p


class SqliteGraphStore:
    """Fallback over the SQLite mirror tables."""
    backend = "sqlite_mirror"

    def available(self) -> bool:
        return True

    def stats(self) -> dict[str, Any]:
        with session_scope() as s:
            nodes = dict(s.execute(select(PaperEntity.entity_type, func.count(func.distinct(PaperEntity.entity_id)))
                                   .group_by(PaperEntity.entity_type)).all())
            nodes["Paper"] = s.scalar(select(func.count()).select_from(Paper)) or 0
            nodes["Evidence"] = s.scalar(select(func.count()).select_from(Chunk)) or 0
            nodes["Measurement"] = s.scalar(select(func.count()).select_from(Measurement)) or 0
            rels = dict(s.execute(select(Relation.rel_type, func.count()).group_by(Relation.rel_type)).all())
        return {"backend": self.backend, "nodes": nodes, "relationships": rels,
                "total_nodes": sum(nodes.values()), "total_relationships": sum(rels.values())}

    def search(self, q: str, labels: list[str] | None, limit: int = 20) -> list[dict[str, Any]]:
        key = compact_key(q)
        with session_scope() as s:
            stmt = select(PaperEntity.entity_id, PaperEntity.entity_type, PaperEntity.name,
                          func.count().label("n")).where(
                or_(PaperEntity.normalized == key, PaperEntity.normalized.like(f"%{key}%"),
                    PaperEntity.name.ilike(f"%{q}%")))
            if labels:
                stmt = stmt.where(PaperEntity.entity_type.in_(labels))
            else:
                stmt = stmt.where(PaperEntity.entity_type != "ResearchFinding")
            stmt = stmt.order_by((PaperEntity.normalized == key).desc()).group_by(PaperEntity.entity_id, PaperEntity.entity_type, PaperEntity.name).limit(limit * 3)
            rows = s.execute(stmt).all()
            res = [{"id": r[0], "label": r[1], "name": r[2],
                    "score": (10.0 if compact_key(r[2]) == key else 5.0) + min(r[3], 50) / 50} for r in rows]
            if not labels or "Paper" in labels:
                for p in s.execute(select(Paper).where(or_(Paper.title.ilike(f"%{q}%"),
                                                           Paper.doi_normalized == q.lower())).limit(limit)).scalars():
                    res.append({"id": p.paper_id, "label": "Paper", "name": p.title, "score": 4.0})
        res.sort(key=lambda r: -r["score"])
        seen, out = set(), []
        for r in res:
            if r["id"] not in seen:
                seen.add(r["id"])
                out.append(r)
        return out[:limit]

    def _node(self, s, nid: str) -> dict[str, Any] | None:
        if nid.startswith("P") and (p := s.get(Paper, nid)) is not None:
            return {"id": p.paper_id, "label": "Paper", "name": p.title,
                    "props": {"paper_id": p.paper_id, "title": p.title, "doi": p.doi, "excel_row": p.excel_row,
                              "duplicate_doi": p.duplicate_doi}}
        if (c := s.get(Chunk, nid)) is not None:
            return {"id": c.chunk_id, "label": "Evidence", "name": f"{c.section} #{c.chunk_index + 1}",
                    "props": {"paper_id": c.paper_id, "section": c.section, "source_column": c.source_column,
                              "excel_row": c.excel_row, "text": c.text, "evidence_refs": c.evidence_refs}}
        if (m := s.get(Measurement, nid)) is not None:
            return {"id": m.measurement_id, "label": "Measurement",
                    "name": f"{m.measurement_type} {m.value_text} {m.unit}",
                    "props": {k: getattr(m, k) for k in ("paper_id", "measurement_type", "value", "unit",
                              "current_density", "current_density_unit", "electrolyte", "ir_compensation",
                              "sample_label", "source_text", "confidence", "chunk_id")}}
        e = s.execute(select(PaperEntity).where(PaperEntity.entity_id == nid).limit(1)).scalar_one_or_none()
        if e is None:
            return None
        return {"id": e.entity_id, "label": e.entity_type, "name": e.name, "props": dict(e.properties or {})}

    def explore(self, entity_id: str, limit: int = 50, rel_types: list[str] | None = None,
                labels: list[str] | None = None) -> dict[str, Any] | None:
        with session_scope() as s:
            node = self._node(s, entity_id)
            if node is None:
                return None
            stmt = select(Relation).where(or_(Relation.source_id == entity_id, Relation.target_id == entity_id))
            if rel_types:
                stmt = stmt.where(Relation.rel_type.in_(rel_types))
            rels = s.execute(stmt.order_by(Relation.confidence.desc()).limit(limit * 4)).scalars().all()
            edges, seen = [], set()
            for r in rels:
                out = r.source_id == entity_id
                oid = r.target_id if out else r.source_id
                olabel = r.target_type if out else r.source_type
                if labels and olabel not in labels:
                    continue
                k = (r.rel_type, oid, out)
                if k in seen:
                    continue
                seen.add(k)
                other = self._node(s, oid) or {"id": oid, "label": olabel, "name": oid, "props": {}}
                edges.append({"type": r.rel_type, "direction": "out" if out else "in",
                              "props": {**(r.properties or {}), "paper_id": r.paper_id, "chunk_id": r.chunk_id,
                                        "confidence": r.confidence},
                              "node": other})
                if len(edges) >= limit:
                    break
        return {"backend": self.backend, "node": node, "edges": edges}

    def papers_for_nodes(self, ids: list[str], limit: int = 500) -> list[dict[str, Any]]:
        if not ids:
            return []
        out: list[dict[str, Any]] = []
        with session_scope() as s:
            direct = s.execute(select(Relation).where(Relation.target_id.in_(ids), Relation.source_type == "Paper")
                               .limit(limit)).scalars().all()
            for r in direct:
                out.append({"node_id": r.target_id, "paper_id": r.paper_id, "rel": r.rel_type,
                            "basis": (r.properties or {}).get("basis"), "chunk_id": r.chunk_id,
                            "evidence": (r.properties or {}).get("evidence"), "sample": None, "hops": 1})
            via = s.execute(select(Relation).where(Relation.target_id.in_(ids), Relation.source_type == "Sample")
                            .limit(limit)).scalars().all()
            names = dict(s.execute(select(PaperEntity.entity_id, PaperEntity.name)
                                   .where(PaperEntity.entity_id.in_({r.source_id for r in via}))).all()) if via else {}
            for r in via:
                out.append({"node_id": r.target_id, "paper_id": r.paper_id, "rel": r.rel_type,
                            "basis": (r.properties or {}).get("basis"), "chunk_id": r.chunk_id,
                            "evidence": (r.properties or {}).get("evidence"), "sample": names.get(r.source_id),
                            "hops": 2})
            cond = s.execute(select(Relation).where(Relation.target_id.in_(ids), Relation.rel_type == "UNDER_CONDITION")
                             .limit(limit)).scalars().all()
            for r in cond:
                out.append({"node_id": r.target_id, "paper_id": r.paper_id, "rel": r.rel_type,
                            "basis": (r.properties or {}).get("basis"), "chunk_id": None, "evidence": None,
                            "sample": None, "hops": 2})
        return out[:limit]

    def samples_with_relations(self, types: list[str], limit: int = 200) -> list[dict[str, Any]]:
        with session_scope() as s:
            rels = s.execute(select(Relation).where(Relation.source_type == "Sample", Relation.rel_type.in_(types))
                             ).scalars().all()
            by: dict[str, list[Relation]] = defaultdict(list)
            for r in rels:
                by[r.source_id].append(r)
            keep = [sid for sid, rs in by.items() if {r.rel_type for r in rs} >= set(types)][:limit]
            names = dict(s.execute(select(PaperEntity.entity_id, PaperEntity.name)
                                   .where(PaperEntity.entity_id.in_({r.target_id for sid in keep for r in by[sid]} | set(keep)))
                                   ).all()) if keep else {}
            mrows = s.execute(select(Measurement.measurement_id, Measurement.chunk_id, Measurement.measurement_type,
                                     Measurement.value_text, Measurement.unit)
                              .where(Measurement.sample_id.in_(keep))).all() if keep else []
            mchunks = {r[0]: r[1] for r in mrows}
            names.update({r[0]: f"{r[2]} {r[3]} {r[4]}" for r in mrows})
            out = []
            for sid in keep:
                rs = by[sid]
                out.append({"paper_id": rs[0].paper_id, "sample_id": sid, "sample": names.get(sid, sid),
                            "links": [{"rel": r.rel_type, "name": names.get(r.target_id, r.target_id),
                                       "chunk_id": r.chunk_id or mchunks.get(r.target_id),
                                       "basis": (r.properties or {}).get("basis")} for r in rs]})
        return out

    def named_query(self, name: str, params: dict[str, Any], limit: int = 100) -> list[dict[str, Any]]:
        if name not in NAMED_QUERY_PARAMS:
            raise KeyError(name)
        p = _named_params(name, params)
        with session_scope() as s:
            papers = {x.paper_id: x for x in s.execute(select(Paper)).scalars()}

            def pinfo(pid: str) -> dict[str, Any]:
                pp = papers.get(pid)
                return {"paper_id": pid, "title": pp.title if pp else None, "doi": pp.doi if pp else None}

            def ents(etype: str, **flt) -> dict[str, PaperEntity]:
                stmt = select(PaperEntity).where(PaperEntity.entity_type == etype)
                return {e.entity_id: e for e in s.execute(stmt).scalars()
                        if all((e.properties or {}).get(k) == v for k, v in flt.items())}

            rels = lambda t: s.execute(select(Relation).where(Relation.rel_type == t)).scalars().all()  # noqa: E731
            snames = {e.entity_id: e for e in ents("Sample").values()}
            res: list[dict[str, Any]] = []
            if name == "papers_reporting_material":
                f = p["formula"]
                by: dict[str, dict] = {}
                for r in rels("MENTIONS_MATERIAL"):
                    if r.target_id == f"MAT:{f}":
                        d = by.setdefault(r.paper_id, {**pinfo(r.paper_id), "samples": set(), "evidence_chunks": set()})
                        d["evidence_chunks"].add(r.chunk_id)
                for r in rels("CONTAINS"):
                    if r.target_id == f"MAT:{f}" and r.paper_id in by:
                        by[r.paper_id]["samples"].add(snames[r.source_id].name if r.source_id in snames else r.source_id)
                res = list(by.values())
            elif name == "catalysts_by_synthesis":
                meth = p["method"].lower()
                mids = {k: e.name for k, e in ents("SynthesisMethod").items() if meth in e.name.lower()}
                by = {}
                for r in rels("USES_METHOD"):
                    if r.target_id in mids:
                        d = by.setdefault(r.paper_id, {**pinfo(r.paper_id), "method": mids[r.target_id],
                                                       "samples_linked_in_same_clause": set(), "evidence_chunks": set()})
                        d["evidence_chunks"].add(r.chunk_id)
                for r in rels("PREPARED_USING"):
                    if r.target_id in mids and r.paper_id in by:
                        by[r.paper_id]["samples_linked_in_same_clause"].add(
                            snames[r.source_id].name if r.source_id in snames else r.source_id)
                res = list(by.values())
            elif name == "samples_with_nickel_sulfide":
                ns = {k: e.name for k, e in ents("Material").items() if (e.properties or {}).get("is_nickel_sulfide")}
                by = {}
                for r in rels("CONTAINS"):
                    if r.target_id in ns and r.source_id in snames:
                        smp = snames[r.source_id]
                        d = by.setdefault(r.source_id, {**pinfo(r.paper_id), "sample": smp.name,
                                                        "role": (smp.properties or {}).get("role"),
                                                        "nickel_sulfides": set(), "evidence_chunks": set()})
                        d["nickel_sulfides"].add(ns[r.target_id])
                        d["evidence_chunks"].add(r.chunk_id)
                res = list(by.values())
            elif name in ("oer_at_current_density", "materials_with_durability"):
                stmt = select(Measurement)
                if name == "oer_at_current_density":
                    stmt = stmt.where(Measurement.measurement_type == "overpotential",
                                      Measurement.current_density == p["current_density"],
                                      Measurement.current_density_unit == p["unit"], Measurement.reaction == "OER"
                                      ).order_by(Measurement.value)
                else:
                    stmt = stmt.where(Measurement.measurement_type.in_(["stability_duration", "stability_cycles"])
                                      ).order_by(Measurement.excel_row)
                contains = defaultdict(set)
                for r in rels("CONTAINS"):
                    contains[r.source_id].add(r.target_id.removeprefix("MAT:"))
                for m in s.execute(stmt.limit(limit)).scalars():
                    row = {**pinfo(m.paper_id), "sample": m.sample_label, "value": m.value, "unit": m.unit,
                           "electrolyte": m.electrolyte, "evidence_chunks": [m.chunk_id]}
                    if name == "oer_at_current_density":
                        row.update(ir_compensation=m.ir_compensation, confidence=m.confidence)
                    else:
                        row.update(current_density=m.current_density,
                                   materials=sorted(contains.get(m.sample_id or "", set())))
                    res.append(row)
            elif name == "samples_in_electrolyte":
                by = {}
                for m in s.execute(select(Measurement).where(Measurement.electrolyte.is_not(None))).scalars():
                    if compact_key(m.electrolyte) == p["electrolyte_key"]:
                        d = by.setdefault(m.paper_id, {**pinfo(m.paper_id), "samples": set(), "electrolyte": m.electrolyte,
                                                       "evidence_chunks": set()})
                        if m.sample_label:
                            d["samples"].add(m.sample_label)
                        d["evidence_chunks"].add(m.chunk_id)
                res = list(by.values())
            elif name == "papers_comparing_modified_unmodified":
                by = defaultdict(lambda: {"ref": set(), "mod": set()})
                for e in snames.values():
                    role = (e.properties or {}).get("role")
                    if role == "reference":
                        by[e.paper_id]["ref"].add(e.name)
                    elif role in ("modified", "variant"):
                        by[e.paper_id]["mod"].add(e.name)
                fnd = defaultdict(set)
                for e in ents("ResearchFinding", statement_type="reported_comparison").values():
                    fnd[e.paper_id].add(e.chunk_id)
                res = [{**pinfo(pid), "reference_samples": v["ref"], "modified_samples": v["mod"],
                        "evidence_chunks": fnd.get(pid, set())} for pid, v in by.items() if v["ref"] and v["mod"]]
            elif name == "materials_and_methods":
                contains = defaultdict(set)
                for r in rels("CONTAINS"):
                    contains[r.source_id].add(r.target_id.removeprefix("MAT:"))
                meths = {k: e.name for k, e in ents("SynthesisMethod").items()}
                agg: dict[tuple[str, str], dict] = {}
                for r in rels("PREPARED_USING"):
                    for mat in contains.get(r.source_id, ()):
                        d = agg.setdefault((mat, meths.get(r.target_id, r.target_id)),
                                           {"papers": set(), "evidence_chunks": set()})
                        d["papers"].add(r.paper_id)
                        d["evidence_chunks"].add(r.chunk_id)
                res = sorted(({"material": k[0], "method": k[1], "papers": len(v["papers"]),
                               "paper_ids": sorted(v["papers"])[:10], "evidence_chunks": list(v["evidence_chunks"])[:10]}
                              for k, v in agg.items()), key=lambda x: -x["papers"])
            elif name == "papers_reporting_phase":
                phs = {k: e for k, e in ents("CrystalPhase").items()
                       if (e.properties or {}).get("formula") == p["formula"]
                       and (p["crystal_system"] is None or (e.properties or {}).get("crystal_system") == p["crystal_system"])}
                by = {}
                for r in rels("REPORTS_PHASE"):
                    if r.target_id in phs:
                        d = by.setdefault(r.paper_id, {**pinfo(r.paper_id), "phases": set(), "evidence_chunks": set()})
                        d["phases"].add(phs[r.target_id].name)
                        d["evidence_chunks"].add(r.chunk_id)
                res = list(by.values())
        for r in res:
            for k, v in list(r.items()):
                if isinstance(v, set):
                    r[k] = sorted(x for x in v if x)
        return res[:limit]


def get_graph_store() -> Neo4jGraphStore | SqliteGraphStore:
    """Neo4j when reachable, else the labelled SQLite mirror."""
    neo = Neo4jGraphStore()
    try:
        if neo.available():
            return neo
    except Exception:
        pass
    return SqliteGraphStore()
