"""Paper browsing, detail, facets, comparison and analytics queries (SQLite)."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

from sqlalchemy import and_, func, or_, select

from app.ingestion.normalizer import compact_key
from app.ingestion.sections import SECTIONS, label
from app.models.database import session_scope
from app.models.measurement import Measurement
from app.models.paper import Chunk, Paper, PaperEntity, Relation

YEAR_RX = re.compile(r"\b(20[0-2]\d|19[89]\d)\b")


def _year(fields: list[dict]) -> int | None:
    for f in fields:
        if f["section"] in ("article_identity", "summary"):
            m = YEAR_RX.search(f["text"][:400])
            if m:
                return int(m.group(1))
    return None


def _paper_ids_with_entity(s, etype: str, term: str) -> set[str]:
    key = compact_key(term)
    rows = s.execute(select(PaperEntity.paper_id).where(
        PaperEntity.entity_type == etype,
        or_(PaperEntity.normalized == key, PaperEntity.name.ilike(f"%{term}%")))).scalars()
    return set(rows)


def list_papers(q: str | None = None, doi: str | None = None, material: str | None = None,
                method: str | None = None, topic: str | None = None, duplicate_only: bool = False,
                page: int = 1, page_size: int = 25) -> dict[str, Any]:
    with session_scope() as s:
        stmt = select(Paper)
        if q:
            stmt = stmt.where(or_(Paper.title.ilike(f"%{q}%"), Paper.doi.ilike(f"%{q}%"), Paper.sr_no == q))
        if doi:
            stmt = stmt.where(Paper.doi_normalized.ilike(f"%{doi.lower().strip()}%"))
        if duplicate_only:
            stmt = stmt.where(Paper.duplicate_doi.is_(True))
        ids: set[str] | None = None
        for etype, term in (("Material", material), ("SynthesisMethod", method), ("ResearchTopic", topic)):
            if term:
                found = _paper_ids_with_entity(s, etype, term)
                if etype == "Material":
                    found |= {r for r in s.execute(select(Relation.paper_id).where(
                        Relation.rel_type == "CONTAINS", Relation.target_id == f"MAT:{term}")).scalars()}
                ids = found if ids is None else ids & found
        if ids is not None:
            stmt = stmt.where(Paper.paper_id.in_(ids or {"__none__"}))
        total = s.scalar(select(func.count()).select_from(stmt.subquery())) or 0
        rows = s.execute(stmt.order_by(Paper.excel_row).offset((page - 1) * page_size).limit(page_size)).scalars().all()
        pids = [p.paper_id for p in rows]
        ent = defaultdict(lambda: defaultdict(list))
        for pid, et, name in s.execute(select(PaperEntity.paper_id, PaperEntity.entity_type, PaperEntity.name).where(
                PaperEntity.paper_id.in_(pids),
                PaperEntity.entity_type.in_(["Material", "SynthesisMethod", "Sample", "ResearchTopic"]))).all():
            if name not in ent[pid][et]:
                ent[pid][et].append(name)
        mcount = dict(s.execute(select(Measurement.paper_id, func.count()).where(Measurement.paper_id.in_(pids))
                                .group_by(Measurement.paper_id)).all())
        items = [{
            "paper_id": p.paper_id, "sr_no": p.sr_no, "excel_row": p.excel_row, "title": p.title, "doi": p.doi,
            "duplicate_doi": p.duplicate_doi, "layout": p.layout, "year": _year(p.fields),
            "materials": ent[p.paper_id]["Material"][:8], "methods": ent[p.paper_id]["SynthesisMethod"][:5],
            "topics": ent[p.paper_id]["ResearchTopic"][:5], "n_samples": len(ent[p.paper_id]["Sample"]),
            "n_measurements": mcount.get(p.paper_id, 0),
        } for p in rows]
    return {"items": items, "total": total, "page": page, "page_size": page_size}


def paper_detail(paper_id: str) -> dict[str, Any] | None:
    with session_scope() as s:
        p = s.get(Paper, paper_id)
        if p is None:
            return None
        chunks = s.execute(select(Chunk).where(Chunk.paper_id == paper_id)
                           .order_by(Chunk.source_column, Chunk.chunk_index)).scalars().all()
        ents = s.execute(select(PaperEntity).where(PaperEntity.paper_id == paper_id)).scalars().all()
        meas = s.execute(select(Measurement).where(Measurement.paper_id == paper_id)
                         .order_by(Measurement.measurement_type, Measurement.excel_row)).scalars().all()
        dups = []
        if p.duplicate_group:
            dups = [{"paper_id": d.paper_id, "title": d.title, "excel_row": d.excel_row}
                    for d in s.execute(select(Paper).where(Paper.paper_id.in_(p.duplicate_group))).scalars()]
        grouped: dict[str, list[dict]] = defaultdict(list)
        for e in ents:
            if e.entity_type == "ResearchFinding":
                continue
            grouped[e.entity_type].append({"id": e.entity_id, "name": e.name, "properties": e.properties,
                                           "section": e.section, "method": e.extraction_method,
                                           "confidence": e.confidence, "chunk_id": e.chunk_id})
        findings = [{"id": e.entity_id, "text": (e.properties or {}).get("text"), "section": e.section,
                     "statement_type": (e.properties or {}).get("statement_type"), "chunk_id": e.chunk_id}
                    for e in ents if e.entity_type == "ResearchFinding"]
        locs = Counter(loc for c in chunks for loc in (c.locations or []))
        order = list(SECTIONS)
        fields = sorted(p.fields, key=lambda f: order.index(f["section"]) if f["section"] in order else 99)
        return {
            "paper_id": p.paper_id, "sr_no": p.sr_no, "excel_row": p.excel_row, "title": p.title, "doi": p.doi,
            "doi_url": f"https://doi.org/{p.doi_normalized}" if p.doi_normalized else None,
            "year": _year(p.fields), "duplicate_doi": p.duplicate_doi, "duplicates": dups, "layout": p.layout,
            "layout_confidence": p.layout_confidence, "empty_fields": p.empty_fields,
            "sections": [{**f, "label": label(f["section"]),
                          "header_mismatch": not _hdr_ok(f["source_column"], f["section"])} for f in fields],
            "raw_row": p.raw_row,
            "entities": grouped,
            "findings": findings,
            "measurements": [{c.name: getattr(m, c.name) for c in Measurement.__table__.columns} for m in meas],
            "evidence_locations": [{"location": k, "count": v} for k, v in locs.most_common(60)],
            "chunks": [{"chunk_id": c.chunk_id, "section": c.section, "section_label": label(c.section),
                        "source_column": c.source_column, "chunk_index": c.chunk_index,
                        "evidence_refs": c.evidence_refs, "locations": c.locations} for c in chunks],
        }


def _hdr_ok(col: str, section: str) -> bool:
    from app.ingestion.sections import match_header
    return (match_header(col) or "") == f"h_{section}" or section == "summary"


def facets(limit: int = 40) -> dict[str, list[dict[str, Any]]]:
    out = {}
    with session_scope() as s:
        for et in ("Material", "SynthesisMethod", "ResearchTopic", "Morphology", "DopingStrategy", "Component",
                   "ExperimentalCondition"):
            rows = s.execute(select(PaperEntity.name, func.count(func.distinct(PaperEntity.paper_id)).label("n"))
                             .where(PaperEntity.entity_type == et).group_by(PaperEntity.name)
                             .order_by(func.count(func.distinct(PaperEntity.paper_id)).desc()).limit(limit)).all()
            out[et] = [{"name": n, "papers": c} for n, c in rows]
    return out


def search_papers(q: str, limit: int = 20) -> list[dict[str, Any]]:
    from app.retrieval.hybrid_retriever import get_index, keyword_search
    idx = get_index()
    hits, _ = keyword_search(q, limit * 4, idx)
    seen: dict[str, dict[str, Any]] = {}
    for cid, score in hits:
        m = idx.chunks[cid]
        if m.paper_id not in seen:
            seen[m.paper_id] = {"paper_id": m.paper_id, "title": m.title, "doi": m.doi, "excel_row": m.excel_row,
                                "score": round(score, 3), "matched_section": label(m.section),
                                "snippet": m.text[:240]}
    with session_scope() as s:
        for p in s.execute(select(Paper).where(or_(Paper.title.ilike(f"%{q}%"), Paper.doi.ilike(f"%{q}%")))
                           .limit(limit)).scalars():
            seen.setdefault(p.paper_id, {"paper_id": p.paper_id, "title": p.title, "doi": p.doi,
                                         "excel_row": p.excel_row, "score": 99.0, "matched_section": "title/DOI",
                                         "snippet": ""})
    return sorted(seen.values(), key=lambda x: -x["score"])[:limit]


def comparison(measurement_type: str = "overpotential", current_density: float | None = None,
               electrolyte: str | None = None, material: str | None = None, sample: str | None = None,
               paper_ids: list[str] | None = None, min_confidence: float = 0.0, attributed_only: bool = True,
               limit: int = 300) -> dict[str, Any]:
    """Rows grouped into condition-compatible groups (type, current density, electrolyte, iR status)."""
    with session_scope() as s:
        stmt = select(Measurement, Paper.title, Paper.doi).join(Paper, Paper.paper_id == Measurement.paper_id).where(
            Measurement.measurement_type == measurement_type, Measurement.confidence >= min_confidence)
        if current_density is not None:
            stmt = stmt.where(Measurement.current_density == current_density)
        if electrolyte:
            stmt = stmt.where(Measurement.electrolyte.ilike(f"%{electrolyte}%"))
        if sample:
            stmt = stmt.where(Measurement.sample_label.ilike(f"%{sample}%"))
        if material:
            stmt = stmt.where(Measurement.sample_label.ilike(f"%{material}%"))
        if paper_ids:
            stmt = stmt.where(Measurement.paper_id.in_(paper_ids))
        if attributed_only:
            stmt = stmt.where(Measurement.sample_label.is_not(None))
        if measurement_type == "overpotential":
            stmt = stmt.where(or_(Measurement.reaction == "OER", Measurement.reaction.is_(None)))
        rows = s.execute(stmt.order_by(Measurement.value).limit(limit)).all()
    out = []
    groups: dict[str, list[int]] = defaultdict(list)
    for i, (m, title, doi) in enumerate(rows):
        ir = m.ir_compensation or "iR not stated"
        key = (f"{m.measurement_type} | j={m.current_density:g} {m.current_density_unit}" if m.current_density is not None
               else f"{m.measurement_type} | current density not stated") + f" | {m.electrolyte or 'electrolyte not stated'}"
        groups[key].append(i)
        out.append({"measurement_id": m.measurement_id, "paper_id": m.paper_id, "title": title, "doi": doi,
                    "sample": m.sample_label, "value": m.value, "unit": m.unit, "current_density": m.current_density,
                    "current_density_unit": m.current_density_unit, "electrolyte": m.electrolyte,
                    "ir_compensation": ir, "reference_electrode": m.reference_electrode, "reaction": m.reaction,
                    "condition_source": m.condition_source, "confidence": m.confidence,
                    "extraction_method": m.extraction_method, "source_text": m.source_text,
                    "evidence_refs": m.evidence_refs, "excel_row": m.excel_row, "section": label(m.section),
                    "source_column": m.source_column, "chunk_id": m.chunk_id, "group": key,
                    "flag": plausibility_flag(m.measurement_type, m.reaction, m.value, m.current_density)})
    gsum = []
    for k, idxs in sorted(groups.items(), key=lambda x: -len(x[1])):
        irs = Counter(out[i]["ir_compensation"] for i in idxs)
        gsum.append({"group": k, "count": len(idxs), "ir_status": dict(irs),
                     "comparable": out[idxs[0]]["current_density"] is not None and out[idxs[0]]["electrolyte"] is not None,
                     "warning": None if len(irs) == 1 else "iR-correction status differs within this group"})
    return {"rows": out, "groups": gsum, "total": len(out),
            "note": "Values are compared only within a group sharing measurement type, current density and "
                    "electrolyte. Machine-extracted; verify each value against its source text."}


def plausibility_flag(mtype: str, reaction: str | None, value: float, cd: float | None) -> str | None:
    """System heuristic (not a correction): marks values worth re-checking in the source."""
    if mtype == "overpotential" and reaction in ("OER", None) and value < 120:
        return "atypically low for OER — verify in source (may be HER, relative, or a source error)"
    if mtype == "tafel_slope" and value < 15:
        return "atypically low Tafel slope — verify in source"
    return None


def overview() -> dict[str, Any]:
    with session_scope() as s:
        by_type = dict(s.execute(select(Measurement.measurement_type, func.count())
                                 .group_by(Measurement.measurement_type)).all())
        cd = s.execute(select(Measurement.current_density, func.count()).where(
            Measurement.measurement_type == "overpotential", Measurement.current_density.is_not(None))
            .group_by(Measurement.current_density).order_by(func.count().desc()).limit(10)).all()
        el = s.execute(select(Measurement.electrolyte, func.count()).where(Measurement.electrolyte.is_not(None))
                       .group_by(Measurement.electrolyte).order_by(func.count().desc()).limit(10)).all()
        years = Counter(_year(p.fields) for p in s.execute(select(Paper)).scalars())
        ov10 = [v for (v,) in s.execute(select(Measurement.value).where(and_(
            Measurement.measurement_type == "overpotential", Measurement.current_density == 10,
            Measurement.reaction == "OER", Measurement.sample_label.is_not(None))))]
    bins = Counter(int(v // 25 * 25) for v in ov10 if 0 < v < 800)
    f = facets(12)
    return {"measurements_by_type": by_type,
            "overpotential_current_densities": [{"current_density": c, "count": n} for c, n in cd],
            "electrolytes": [{"electrolyte": e, "count": n} for e, n in el],
            "papers_by_year": [{"year": y, "count": n} for y, n in sorted((k, v) for k, v in years.items() if k)],
            "overpotential_10_histogram": [{"bin": f"{b}-{b + 25}", "count": bins[b]} for b in sorted(bins)],
            "top_materials": f["Material"], "top_methods": f["SynthesisMethod"], "top_topics": f["ResearchTopic"]}
