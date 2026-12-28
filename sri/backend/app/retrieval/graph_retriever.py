"""Graph retrieval: link query entities, traverse the graph, return evidence chunks.

Entity linking uses the same vocabularies as ingestion plus a lexicon of
names stored in the graph mirror, so linking is identical for both backends.
"""
from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field

from sqlalchemy import select

from app.agents.router import QueryPlan
from app.ingestion.entity_extractor import CRYSTAL_SYSTEMS, COMPONENTS, MORPHOLOGY, SYNTHESIS, TOPICS, find_electrolytes, find_formulas
from app.ingestion.normalizer import compact_key, search_normalize
from app.models.database import session_scope
from app.models.paper import PaperEntity

log = logging.getLogger(__name__)
LINKABLE = ("Material", "CrystalPhase", "SynthesisMethod", "Morphology", "Component", "DopingStrategy",
            "ResearchTopic", "ExperimentalCondition", "Catalyst")
BASIS_WEIGHT = {"label_contains": 1.0, "same_clause": 0.9, "stated_in_inventory": 1.0, "measurement_attribution": 1.0,
                "label_identity": 0.9, "paper_level": 0.7, "provenance": 0.6}
SECTION_FOR_TYPE = {
    "numerical_measurement": ("oer_activity", "comparisons"),
    "synthesis_methodology": ("preparation", "summary"),
    "durability": ("durability", "comparisons"),
    "experimental_conditions": ("oer_conditions",),
    "comparative": ("oer_activity", "comparisons"),
    "material_discovery": ("sample_inventory", "phases", "components"),
    "multi_hop": ("preparation", "oer_activity", "comparisons"),
    "paper_discovery": ("article_identity", "summary"),
    "factual": ("article_identity", "sample_inventory"),
}


class Lexicon:
    """compact name -> entity ids (built from the graph mirror)."""

    def __init__(self) -> None:
        self.by_key: dict[str, set[str]] = defaultdict(set)
        self.labels: dict[str, str] = {}
        self.names: dict[str, str] = {}
        self.max_words = 4
        self.phases: dict[str, list[tuple[str, str | None]]] = defaultdict(list)  # formula -> [(id, system)]

    def load(self) -> "Lexicon":
        with session_scope() as s:
            rows = s.execute(select(PaperEntity.entity_id, PaperEntity.entity_type, PaperEntity.name,
                                    PaperEntity.normalized).where(PaperEntity.entity_type.in_(LINKABLE))
                             .distinct()).all()
            for eid, props in s.execute(select(PaperEntity.entity_id, PaperEntity.properties)
                                        .where(PaperEntity.entity_type == "CrystalPhase")).all():
                pr = props or {}
                if pr.get("formula") and (eid, pr.get("crystal_system")) not in self.phases[pr["formula"]]:
                    self.phases[pr["formula"]].append((eid, pr.get("crystal_system")))
        for eid, etype, name, norm in rows:
            for k in {compact_key(name), norm}:
                if k and len(k) >= 2:
                    self.by_key[k].add(eid)
            self.labels[eid] = etype
            self.names[eid] = name
        return self

    def link(self, question: str) -> dict[str, list[str]]:
        """Entity ids grouped by type."""
        found: dict[str, set[str]] = defaultdict(set)
        q = question
        # vocab regexes (same as ingestion)
        for vocab, prefix, etype in ((SYNTHESIS, "SYN", "SynthesisMethod"), (MORPHOLOGY, "MOR", "Morphology"),
                                     (TOPICS, "TOP", "ResearchTopic")):
            for name, rx in vocab.items():
                if re.search(rx, q, re.I):
                    found[etype].add(f"{prefix}:{compact_key(name)}")
        for name, (rx, _) in COMPONENTS.items():
            if re.search(rx, q, re.I if not rx.startswith(r"\b") else 0):
                found["Component"].add(f"CMP:{compact_key(name)}")
        for el in find_electrolytes(q):
            found["ExperimentalCondition"].add(f"COND:{compact_key(el)}")
        if re.search(r"\balkaline\b", q, re.I):
            for eid, lbl in self.labels.items():
                if lbl == "ExperimentalCondition" and re.search(r"koh|naoh|lioh|alkaline", eid):
                    found["ExperimentalCondition"].add(eid)
        systems = {m.group(0).lower() for m in re.finditer(CRYSTAL_SYSTEMS, q, re.I)}
        phase_q = bool(systems) or bool(re.search(r"\bphases?\b|crystal|JCPDS|XRD", q, re.I))
        for f, _ in find_formulas(q):
            found["Material"].add(f"MAT:{f}")
            if phase_q:
                for pid, sysname in self.phases.get(f, []):
                    if not systems or (sysname and any(sysname.startswith(x.split("-")[0]) for x in systems)):
                        found["CrystalPhase"].add(pid)
        if re.search(r"nickel sulfide|nickel sulphide|\bNi\s?S\b|\bNixSy\b", q, re.I):
            for eid, lbl in self.labels.items():
                if lbl == "Material" and eid in ("MAT:NiS", "MAT:NiS2", "MAT:Ni3S2", "MAT:Ni3S4", "MAT:Ni9S8",
                                                  "MAT:Ni7S6", "MAT:Ni17S18"):
                    found["Material"].add(eid)
        # n-gram lexicon (case-insensitive formulas, sample/catalyst labels)
        toks = re.findall(r"[^\s,;?!()]+", search_normalize(q))
        for n in range(min(self.max_words, len(toks)), 0, -1):
            for i in range(len(toks) - n + 1):
                key = compact_key(" ".join(toks[i:i + n]))
                if len(key) < 3 or key.isdigit():
                    continue
                for eid in self.by_key.get(key, ()):
                    found[self.labels.get(eid, "Entity")].add(eid)
        known = set(self.labels)
        out = {k: sorted(x for x in v if x in known) for k, v in found.items()}
        return {k: v for k, v in out.items() if v}


@dataclass
class GraphHit:
    chunk_id: str
    score: float
    paper_id: str
    paths: list[str] = field(default_factory=list)


REL_TERMS = {
    "PREPARED_USING": r"synthes|prepar|fabricat|method",
    "HAS_MORPHOLOGY": r"morpholog|nanostruct|shape|structure",
    "HAS_MEASUREMENT": r"activity|performance|overpotential|tafel|electrochem|stabilit|durab",
    "HAS_PHASE": r"\bphases?\b|crystal",
    "HAS_DOPING_STRATEGY": r"dop|substitut",
    "HAS_COMPONENT": r"composite|component|heterostruct|support",
}


class GraphRetriever:
    def __init__(self, store, lexicon: Lexicon, chunks_by_paper: dict[str, list[tuple[str, str]]]):
        self.store = store
        self.lex = lexicon
        self.chunks_by_paper = chunks_by_paper  # paper_id -> [(chunk_id, section)]

    def search(self, question: str, plan: QueryPlan, k: int) -> tuple[list[GraphHit], dict]:
        linked = self.lex.link(question)
        ids = [i for v in linked.values() for i in v][:60]
        trace = {"backend": getattr(self.store, "backend", "unknown"), "linked_entities": {
            t: [self.lex.names.get(i, i) for i in v][:10] for t, v in linked.items()}}
        if not ids:
            if plan.query_type == "multi_hop":
                return self._pattern(question, k, trace)
            trace["note"] = "no graph entities linked"
            return [], trace
        try:
            rows = self.store.papers_for_nodes(ids, limit=3000)
        except Exception as exc:
            trace["error"] = str(exc)
            log.warning("graph retrieval failed: %s", exc)
            return [], trace
        types_by_id = {i: t for t, v in linked.items() for i in v}
        paper_types: dict[str, set[str]] = defaultdict(set)
        paper_score: dict[str, float] = defaultdict(float)
        chunk_score: dict[str, float] = defaultdict(float)
        chunk_paper: dict[str, str] = {}
        paths: dict[str, list[str]] = defaultdict(list)
        for r in rows:
            pid, nid = r["paper_id"], r["node_id"]
            w = BASIS_WEIGHT.get(r.get("basis") or "", 0.6) / (1 if r.get("hops", 1) == 1 else 1.1)
            paper_types[pid].add(types_by_id.get(nid, "x") + ":" + nid)
            paper_score[pid] = max(paper_score[pid], w)
            desc = f"{'Sample ' + r['sample'] + ' ' if r.get('sample') else ''}-[{r['rel']}]→ {self.lex.names.get(nid, nid)}" \
                   f" ({r.get('basis') or 'n/a'})"
            if r.get("chunk_id"):
                chunk_score[r["chunk_id"]] += w
                chunk_paper[r["chunk_id"]] = pid
                if len(paths[r["chunk_id"]]) < 4 and desc not in paths[r["chunk_id"]]:
                    paths[r["chunk_id"]].append(desc)
        # papers matching more distinct linked entities rank higher (multi-hop intersection)
        n_types = max(1, len({t for t in linked}))
        cover = {pid: len({x.split(":", 1)[0] for x in v}) / n_types for pid, v in paper_types.items()}
        ent_count = {pid: len(v) for pid, v in paper_types.items()}
        ranked_papers = sorted(paper_score, key=lambda p: (-cover[p], -ent_count[p], -paper_score[p]))[: max(k, 15)]
        hits: dict[str, GraphHit] = {}
        sections = SECTION_FOR_TYPE.get(plan.query_type, ())
        for rank, pid in enumerate(ranked_papers):
            base = cover[pid] * 2 + ent_count[pid] * 0.1 + paper_score[pid] - rank * 0.01
            for cid, cs in chunk_score.items():
                if chunk_paper.get(cid) == pid:
                    hits[cid] = GraphHit(cid, base + cs * 0.2, pid, paths[cid])
            for cid, sec in self.chunks_by_paper.get(pid, []):
                if sec in sections and cid not in hits:
                    hits[cid] = GraphHit(cid, base * 0.9, pid,
                                         [f"Paper linked to {', '.join(sorted({x.split(':', 1)[0] for x in paper_types[pid]}))};"
                                          f" section '{sec}' selected for {plan.query_type}"])
        if plan.query_type == "multi_hop":
            extra, _ = self._pattern(question, k, {})
            for h in extra:
                if h.paper_id in paper_score and h.chunk_id not in hits:
                    h.score += 1.0
                    hits[h.chunk_id] = h
        out = sorted(hits.values(), key=lambda h: -h.score)[:k]
        trace.update(papers_matched=len(paper_score), papers_full_coverage=sum(1 for v in cover.values() if v >= 1),
                     hits=len(out))
        return out, trace

    def _pattern(self, question: str, k: int, trace: dict) -> tuple[list[GraphHit], dict]:
        """Multi-hop over relation types: samples linked to all requested aspects."""
        types = [t for t, rx in REL_TERMS.items() if re.search(rx, question, re.I)]
        trace["pattern_relations"] = types
        if len(types) < 2:
            trace["note"] = "no graph entities or relation pattern linked"
            return [], trace
        try:
            rows = self.store.samples_with_relations(types, limit=300)
        except Exception as exc:
            trace["error"] = str(exc)
            return [], trace
        hits: dict[str, GraphHit] = {}
        for r in rows:
            desc = f"Sample {r['sample']}: " + "; ".join(
                f"{l['rel']}→{l['name']}" for l in r["links"][:4])
            for l in r["links"]:
                cid = l.get("chunk_id")
                if not cid:
                    continue
                h = hits.get(cid) or GraphHit(cid, 0.0, r["paper_id"], [])
                h.score += 1.0 if l.get("basis") in ("same_clause", "label_contains", "measurement_attribution") else 0.6
                if desc not in h.paths and len(h.paths) < 3:
                    h.paths.append(desc)
                hits[cid] = h
        out = sorted(hits.values(), key=lambda h: -h.score)[:k]
        trace.update(pattern_samples=len(rows), hits=len(out))
        return out, trace
