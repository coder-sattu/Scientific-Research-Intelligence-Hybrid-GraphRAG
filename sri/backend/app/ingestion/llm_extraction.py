"""Selective Gemini-assisted extraction with verbatim-quote validation.

Called once per paper (never per cell), only for papers where the rule
extractor found no samples or no overpotential values. Results are cached
by input hash. Any value whose quote is not an exact substring of the
source text, or whose number is not inside the quote, is discarded.
"""
from __future__ import annotations

import logging

from app.ingestion.chunker import ChunkData, extract_locations, extract_refs
from app.ingestion.entity_extractor import (
    Entity, MeasurementData, PaperExtraction, SampleInfo, find_electrolytes,
)
from app.ingestion.normalizer import PaperRecord, compact_key, search_normalize, sha256_text, stable_id
from app.llm.gemini_client import GeminiClient
from app.llm.schemas import LLMExtraction
from app.models.app_tables import ExtractionCache
from app.models.database import session_scope

log = logging.getLogger(__name__)

PROMPT = """You extract structured data from one research-paper record about OER electrocatalysts.
Use ONLY the text below. Do not infer or compute values. Every item must include source_quote:
an exact, contiguous substring copied from the text that contains the value. If unsure, omit the item.

Paper: {title}

[SAMPLE INVENTORY]
{samples}

[OER ACTIVITY]
{activity}

[DURABILITY]
{durability}
"""


def needs_llm(px: PaperExtraction, paper: PaperRecord) -> bool:
    has_activity = bool(paper.section_text("oer_activity"))
    no_ov = not any(m.measurement_type == "overpotential" for m in px.measurements)
    return not px.samples or (has_activity and no_ov)


def _norm(s: str) -> str:
    return " ".join(search_normalize(s).split())


def llm_extract(paper: PaperRecord, px: PaperExtraction, chunks: list[ChunkData], client: GeminiClient) -> dict:
    texts = {k: paper.section_text(k) for k in ("sample_inventory", "oer_activity", "durability")}
    prompt = PROMPT.format(title=paper.title, samples=texts["sample_inventory"][:4000],
                           activity=texts["oer_activity"][:5000], durability=texts["durability"][:3000])
    key = sha256_text(client.model, prompt)
    cached = None
    with session_scope() as s:
        row = s.get(ExtractionCache, key)
        if row is not None:
            cached = row.output
    if cached is None:
        result, _ = client.generate_json(prompt, LLMExtraction, purpose="extraction", temperature=0.0)
        cached = result.model_dump()
        with session_scope() as s:
            s.merge(ExtractionCache(input_hash=key, paper_id=paper.paper_id, model=client.model, output=cached))
    data = LLMExtraction.model_validate(cached)
    return merge_validated(paper, px, chunks, data)


def merge_validated(paper: PaperRecord, px: PaperExtraction, chunks: list[ChunkData], data: LLMExtraction) -> dict:
    stats = {"samples_added": 0, "measurements_added": 0, "rejected": 0}
    full = {f.section: f for f in paper.fields}
    have = {s.key for s in px.samples}
    inv = full.get("sample_inventory")
    for smp in data.samples:
        key = compact_key(smp.label)
        if not key or key in have or not inv or _norm(smp.source_quote) not in _norm(inv.text) \
                or _norm(smp.label) not in _norm(smp.source_quote):
            stats["rejected"] += 1 if key not in have else 0
            continue
        info = SampleInfo(id=stable_id("S", paper.paper_id, key), label=smp.label, key=key, role=smp.role,
                          description=smp.source_quote[:500], aliases=[], source_column=inv.source_column,
                          start=max(0, inv.text.find(smp.label)))
        px.samples.append(info)
        px.add(Entity(type="Sample", id=info.id, name=info.label, normalized=key,
                      props={"role": smp.role, "description": info.description, "paper_id": paper.paper_id},
                      section="sample_inventory", source_column=inv.source_column, source_text=smp.source_quote,
                      method="gemini", confidence=0.7))
        have.add(key)
        stats["samples_added"] += 1
    by_key = {s.key: s for s in px.samples}
    existing = {(m.measurement_type, m.value_text, m.current_density) for m in px.measurements}
    for m in data.measurements:
        sec = next((f for f in (full.get("oer_activity"), full.get("durability"))
                    if f and _norm(m.source_quote) in _norm(f.text)), None)
        if sec is None or _norm(m.value) not in _norm(m.source_quote):
            stats["rejected"] += 1
            continue
        try:
            value = float(m.value)
            cd = float(m.current_density) if m.current_density else None
        except ValueError:
            stats["rejected"] += 1
            continue
        if (m.measurement_type, m.value, cd) in existing:
            continue
        smp = by_key.get(compact_key(m.sample_label or ""))
        pos = max(0, sec.text.find(m.source_quote[:30]))
        el = find_electrolytes(m.source_quote) or ([m.electrolyte] if m.electrolyte else [])
        cid = next((c.chunk_id for c in chunks if c.source_column == sec.source_column
                    and c.char_start <= pos < c.char_end), None)
        px.measurements.append(MeasurementData(
            measurement_id=stable_id("M", paper.paper_id, "llm", m.measurement_type, m.value, m.source_quote[:40], n=16),
            paper_id=paper.paper_id, sample_label=smp.label if smp else m.sample_label,
            sample_id=smp.id if smp else None, measurement_type=m.measurement_type, reaction="OER", value=value,
            value_text=m.value, unit=m.unit, current_density=cd, current_density_unit="mA cm-2" if cd else None,
            electrolyte=el[0] if el else None, ph=None, temperature=None, reference_electrode=None,
            ir_compensation=None, method=None,
            condition_source={"electrolyte": "measurement_text" if el else "not_reported"},
            evidence_refs=extract_refs(m.source_quote), locations=extract_locations(m.source_quote),
            source_text=m.source_quote[:1200], section=sec.section, source_column=sec.source_column,
            excel_row=paper.excel_row, chunk_id=cid, extraction_method="gemini", confidence=0.6,
        ))
        stats["measurements_added"] += 1
    return stats
