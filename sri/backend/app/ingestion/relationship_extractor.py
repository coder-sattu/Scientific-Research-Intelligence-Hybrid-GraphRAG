"""Turn per-paper extractions into graph nodes and relationships.

Every relationship carries:
  basis       - how it was derived: stated_in_inventory | label_contains |
                same_clause | paper_level | measurement_attribution | provenance
  section, chunk_id, evidence (clause text), method, confidence
Sample-level links are only made when the sample label occurs in the
same clause as the entity (or the label itself names it). Otherwise the
link is kept at paper level. No similarity-based links are created.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from app.ingestion.chunker import ChunkData
from app.ingestion.entity_extractor import (
    TOKEN_RX, Entity, PaperExtraction, SampleInfo, find_formulas, formula_class, is_nickel_sulfide, match_samples,
)
from app.ingestion.normalizer import PaperRecord, compact_key, search_normalize
from app.ingestion.sections import label as section_label

NODE_LABELS = {
    "Paper", "Author", "Sample", "Catalyst", "Material", "ChemicalCompound", "CrystalPhase", "SynthesisMethod",
    "DopingStrategy", "Component", "Morphology", "Measurement", "ExperimentalCondition", "ResearchFinding",
    "Evidence", "ResearchTopic",
}
REL_TYPES = {
    "REPORTS", "HAS_EVIDENCE", "HAS_FINDING", "AUTHORED_BY", "IS_A", "CONTAINS", "HAS_PHASE", "PREPARED_USING",
    "HAS_DOPING_STRATEGY", "HAS_COMPONENT", "HAS_MORPHOLOGY", "HAS_MEASUREMENT", "UNDER_CONDITION", "SUPPORTED_BY",
    "FROM_PAPER", "CITES", "USES_METHOD", "REPORTS_PHASE", "REPORTS_MORPHOLOGY", "REPORTS_DOPING",
    "USES_COMPONENT", "HAS_TOPIC", "MENTIONS_MATERIAL", "USES_CHEMICAL", "EXTRACTED_FROM", "MENTIONS_SAMPLE",
    "TESTED_IN",
}


@dataclass
class GraphNode:
    label: str
    id: str
    props: dict[str, Any]


@dataclass
class GraphRel:
    type: str
    src_label: str
    src: str
    tgt_label: str
    tgt: str
    props: dict[str, Any] = field(default_factory=dict)


@dataclass
class PaperGraph:
    paper_id: str
    nodes: list[GraphNode]
    rels: list[GraphRel]


def _prim(v: Any) -> Any:
    """Neo4j-safe property value."""
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (list, tuple)) and all(isinstance(x, (str, int, float, bool)) for x in v):
        return list(v)
    return json.dumps(v, ensure_ascii=False)


def _clean(props: dict[str, Any]) -> dict[str, Any]:
    return {k: _prim(v) for k, v in props.items() if v is not None}


class _Builder:
    def __init__(self, paper: PaperRecord, px: PaperExtraction, chunks: list[ChunkData]):
        self.p = paper
        self.px = px
        self.chunks = chunks
        self.nodes: dict[str, GraphNode] = {}
        self.rels: dict[tuple, GraphRel] = {}

    def node(self, label: str, nid: str, props: dict[str, Any]) -> None:
        assert label in NODE_LABELS, label
        if nid in self.nodes:
            self.nodes[nid].props.update({k: v for k, v in _clean(props).items() if k not in self.nodes[nid].props})
        else:
            self.nodes[nid] = GraphNode(label, nid, _clean(props))

    def rel(self, rtype: str, sl: str, s: str, tl: str, t: str, **props: Any) -> None:
        assert rtype in REL_TYPES, rtype
        key = (rtype, s, t)
        props.setdefault("paper_id", self.p.paper_id)
        if key in self.rels:
            cur = self.rels[key].props
            cur["confidence"] = max(cur.get("confidence", 0), props.get("confidence", 0))
            return
        self.rels[key] = GraphRel(rtype, sl, s, tl, t, _clean(props))

    def ent_node(self, e: Entity) -> None:
        props = dict(e.props)
        props.update(name=e.name, normalized=e.normalized, extraction_method=e.method, confidence=e.confidence)
        if e.type in ("Sample", "Measurement", "ResearchFinding"):
            props.update(paper_id=self.p.paper_id, section=e.section, source_column=e.source_column,
                         excel_row=self.p.excel_row, source_text=(e.source_text or "")[:1500], chunk_id=e.chunk_id)
        self.node(e.type, e.id, props)

    def mentions_of(self, entity_id: str):
        return [m for m in self.px.mentions if m.entity_id == entity_id]

    def chunk_of(self, col: str, pos: int) -> str | None:
        return next((c.chunk_id for c in self.chunks if c.source_column == col and c.char_start <= pos < c.char_end), None)

    def build(self) -> PaperGraph:
        p, px = self.p, self.px
        pid = p.paper_id
        self.node("Paper", pid, {
            "paper_id": pid, "title": p.title, "doi": p.doi, "doi_normalized": p.doi_normalized,
            "sr_no": p.sr_no, "excel_row": p.excel_row, "duplicate_doi": p.duplicate_doi,
            "duplicate_group": p.duplicate_group, "layout": p.layout.layout, "name": p.title[:200],
            "doping_reported": px.doping_reported,
        })
        # provenance
        for c in self.chunks:
            self.node("Evidence", c.chunk_id, {
                "paper_id": pid, "section": c.section, "section_label": section_label(c.section),
                "source_column": c.source_column, "excel_row": c.excel_row, "chunk_index": c.chunk_index,
                "text": c.text, "evidence_refs": c.evidence_refs, "locations": c.locations,
                "name": f"{section_label(c.section)} #{c.chunk_index + 1}",
            })
            self.rel("HAS_EVIDENCE", "Paper", pid, "Evidence", c.chunk_id, basis="provenance", confidence=1.0)
            self.rel("FROM_PAPER", "Evidence", c.chunk_id, "Paper", pid, basis="provenance", confidence=1.0)

        samples = px.samples
        for e in px.entities.values():
            if e.type in ("Material", "ChemicalCompound", "CrystalPhase", "SynthesisMethod", "Morphology",
                          "Component", "DopingStrategy", "ResearchTopic", "ExperimentalCondition", "ResearchFinding",
                          "Sample"):
                self.ent_node(e)

        for smp in samples:
            self._sample_links(smp)

        for e in px.entities.values():
            ms = self.mentions_of(e.id)
            first = ms[0] if ms else None
            common = dict(section=e.section, chunk_id=e.chunk_id, method=e.method, confidence=e.confidence,
                          evidence=(first.clause if first else e.source_text or "")[:500])
            if e.type == "Material":
                self.rel("MENTIONS_MATERIAL", "Paper", pid, "Material", e.id, basis="paper_level", **common)
            elif e.type == "ChemicalCompound":
                self.rel("USES_CHEMICAL", "Paper", pid, "ChemicalCompound", e.id, basis="paper_level", **common)
            elif e.type == "CrystalPhase":
                self._phase_links(e, ms, common)
            elif e.type == "SynthesisMethod":
                self.rel("USES_METHOD", "Paper", pid, "SynthesisMethod", e.id, basis="paper_level", **common)
                self._clause_links(e, ms, "PREPARED_USING")
            elif e.type == "Morphology":
                self.rel("REPORTS_MORPHOLOGY", "Paper", pid, "Morphology", e.id, basis="paper_level", **common)
                self._clause_links(e, ms, "HAS_MORPHOLOGY")
            elif e.type == "Component":
                self.rel("USES_COMPONENT", "Paper", pid, "Component", e.id, basis="paper_level", **common)
                self._clause_links(e, ms, "HAS_COMPONENT")
            elif e.type == "DopingStrategy":
                self.rel("REPORTS_DOPING", "Paper", pid, "DopingStrategy", e.id, basis="paper_level", **common)
                self._clause_links(e, ms, "HAS_DOPING_STRATEGY")
                dop = e.props.get("dopant")
                for smp in samples:
                    if dop and re.match(rf"^{re.escape(dop)}\s?[-–]", smp.label):
                        self.rel("HAS_DOPING_STRATEGY", "Sample", smp.id, "DopingStrategy", e.id,
                                 basis="label_contains", **{**common, "confidence": 0.7})
            elif e.type == "ResearchTopic":
                self.rel("HAS_TOPIC", "Paper", pid, "ResearchTopic", e.id, basis="paper_level", **common)
            elif e.type == "ResearchFinding":
                self.rel("HAS_FINDING", "Paper", pid, "ResearchFinding", e.id, basis="provenance", **common)
                if e.chunk_id:
                    self.rel("SUPPORTED_BY", "ResearchFinding", e.id, "Evidence", e.chunk_id, basis="provenance",
                             confidence=1.0, section=e.section)
                for smp, _ in match_samples(e.props.get("text", ""), samples):
                    self.rel("MENTIONS_SAMPLE", "ResearchFinding", e.id, "Sample", smp.id, basis="same_clause",
                             confidence=0.8, section=e.section)

        for m in px.measurements:
            self.node("Measurement", m.measurement_id, {
                "paper_id": pid, "name": f"{m.measurement_type} {m.value_text} {m.unit}",
                "measurement_type": m.measurement_type, "reaction": m.reaction, "value": m.value,
                "value_text": m.value_text, "unit": m.unit, "current_density": m.current_density,
                "current_density_unit": m.current_density_unit, "electrolyte": m.electrolyte, "ph": m.ph,
                "temperature": m.temperature, "reference_electrode": m.reference_electrode,
                "ir_compensation": m.ir_compensation, "method": m.method, "sample_label": m.sample_label,
                "condition_source": m.condition_source, "evidence_refs": m.evidence_refs, "locations": m.locations,
                "source_text": m.source_text, "section": m.section, "source_column": m.source_column,
                "excel_row": m.excel_row, "chunk_id": m.chunk_id, "extraction_method": m.extraction_method,
                "confidence": m.confidence,
            })
            self.rel("HAS_MEASUREMENT", "Paper", pid, "Measurement", m.measurement_id, basis="provenance",
                     confidence=1.0, section=m.section)
            if m.sample_id:
                self.rel("HAS_MEASUREMENT", "Sample", m.sample_id, "Measurement", m.measurement_id,
                         basis="measurement_attribution", confidence=m.confidence, section=m.section,
                         evidence=m.source_text[:500])
            if m.electrolyte:
                cid = f"COND:{compact_key(m.electrolyte)}"
                self.node("ExperimentalCondition", cid, {"name": m.electrolyte, "kind": "electrolyte",
                                                         "normalized": compact_key(m.electrolyte)})
                self.rel("UNDER_CONDITION", "Measurement", m.measurement_id, "ExperimentalCondition", cid,
                         basis=m.condition_source.get("electrolyte", "unknown"), confidence=m.confidence)
            if m.chunk_id:
                self.rel("EXTRACTED_FROM", "Measurement", m.measurement_id, "Evidence", m.chunk_id,
                         basis="provenance", confidence=1.0)
        if px.conditions:
            for el in px.conditions.electrolytes:
                cid = f"COND:{compact_key(el)}"
                self.rel("TESTED_IN", "Paper", pid, "ExperimentalCondition", cid, basis="paper_level",
                         confidence=0.85, section="oer_conditions", evidence=px.conditions.source_text[:500])
        return PaperGraph(pid, list(self.nodes.values()), list(self.rels.values()))

    def _sample_links(self, smp: SampleInfo) -> None:
        pid = self.p.paper_id
        chunk = self.chunk_of(smp.source_column, smp.start)
        ev = f"{smp.label}: {smp.description}"[:500]
        self.rel("REPORTS", "Paper", pid, "Sample", smp.id, basis="stated_in_inventory", confidence=0.85,
                 section="sample_inventory", chunk_id=chunk, evidence=ev, role=smp.role)
        if smp.role not in ("substrate", "precursor"):
            cat_id = f"CAT:{smp.key}"
            self.node("Catalyst", cat_id, {"name": smp.label, "normalized": smp.key,
                                           "note": "name-level identity across papers; samples remain paper-scoped"})
            self.rel("IS_A", "Sample", smp.id, "Catalyst", cat_id, basis="label_identity", confidence=0.8,
                     role=smp.role, chunk_id=chunk)
        for text, basis, conf in ((smp.label, "label_contains", 0.9), (smp.description, "same_clause", 0.65)):
            for formula, _ in find_formulas(text):
                if formula_class(formula) != "Material":
                    continue
                mid = f"MAT:{formula}"
                self.node("Material", mid, {"name": formula, "normalized": formula,
                                            "is_nickel_sulfide": is_nickel_sulfide(formula),
                                            "elements": sorted(set(TOKEN_RX.findall(formula)))})
                self.rel("CONTAINS", "Sample", smp.id, "Material", mid, basis=basis, confidence=conf,
                         section="sample_inventory", chunk_id=chunk, evidence=ev)
        key = smp.key
        for e in self.px.entities.values():
            if e.type == "Component" and e.normalized and _label_has_component(search_normalize(smp.label), e.name):
                self.rel("HAS_COMPONENT", "Sample", smp.id, "Component", e.id, basis="label_contains",
                         confidence=0.75, section="sample_inventory", chunk_id=chunk, evidence=ev)

    def _clause_links(self, e: Entity, ms, rtype: str) -> None:
        for m in ms:
            for smp, _ in match_samples(m.clause, self.px.samples):
                self.rel(rtype, "Sample", smp.id, e.type, e.id, basis="same_clause", confidence=0.65,
                         section=m.section, chunk_id=self.chunk_of(m.source_column, m.start), evidence=m.clause[:500])

    def _phase_links(self, e: Entity, ms, common: dict[str, Any]) -> None:
        pid = self.p.paper_id
        formula = e.props.get("formula")
        self.rel("REPORTS_PHASE", "Paper", pid, "CrystalPhase", e.id, basis="paper_level", **common)
        if formula:
            mid = f"MAT:{formula}"
            self.node("Material", mid, {"name": formula, "normalized": formula,
                                        "is_nickel_sulfide": is_nickel_sulfide(formula),
                                        "elements": sorted(set(TOKEN_RX.findall(formula)))})
            self.rel("HAS_PHASE", "Material", mid, "CrystalPhase", e.id, basis="paper_level", **common)
        for m in ms:
            for smp, _ in match_samples(m.clause, self.px.samples):
                self.rel("HAS_PHASE", "Sample", smp.id, "CrystalPhase", e.id, basis="same_clause", confidence=0.65,
                         section="phases", chunk_id=self.chunk_of(m.source_column, m.start), evidence=m.clause[:500])


_COMPONENT_TOKENS = {
    "carbon nanotubes": ("cnt",), "reduced graphene oxide": ("rgo",), "graphene": ("graphene",),
    "layered double hydroxide": ("ldh",), "metal-organic framework": ("mof", "zif"), "MXene": ("mxene", "ti3c2"),
    "nickel foam": ("nf",), "carbon cloth": ("cc",), "carbon paper": ("cp",), "oxyhydroxide": ("ooh",),
    "nitrogen-doped carbon": ("nc",), "iron foam": ("ff",), "NiFe foam": ("nff",),
}


def _label_has_component(sample_key: str, comp_name: str) -> bool:
    toks = _COMPONENT_TOKENS.get(comp_name)
    if not toks:
        return False
    parts = re.split(r"[@/\s\-–]", sample_key)
    for t in toks:
        if t in ("nf", "cc", "cp", "nc", "ff", "nff"):
            if t in parts:
                return True
        elif t in sample_key:
            return True
    return False


def build_paper_graph(paper: PaperRecord, px: PaperExtraction, chunks: list[ChunkData]) -> PaperGraph:
    return _Builder(paper, px, chunks).build()
