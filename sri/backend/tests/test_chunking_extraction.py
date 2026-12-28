"""Chunking, entity/measurement extraction and relationship rules."""
from __future__ import annotations

import pytest

from app.ingestion.chunker import chunk_paper, extract_locations, extract_refs, split_text
from app.ingestion.entity_extractor import extract_paper, find_electrolytes, find_formulas, formula_class
from app.ingestion.excel_loader import load_workbook
from app.ingestion.normalizer import normalize_workbook
from app.ingestion.relationship_extractor import build_paper_graph


@pytest.fixture(scope="module")
def papers(real_xlsx):
    ps, _ = normalize_workbook(load_workbook(real_xlsx))
    return {p.excel_row: p for p in ps}


def test_chunks_cover_all_text_and_respect_size(papers):
    for p in list(papers.values())[:60]:
        chunks = chunk_paper(p, 1000, 150)
        assert all(len(c.text) <= 1000 for c in chunks)
        assert len({c.chunk_id for c in chunks}) == len(chunks)
        for f in p.fields:
            cov = [False] * len(f.text)
            for c in chunks:
                if c.source_column == f.source_column:
                    for i in range(c.char_start, c.char_end):
                        cov[i] = True
            assert all(cov[i] or f.text[i].isspace() for i in range(len(f.text)))
            assert all(c.section == f.section for c in chunks if c.source_column == f.source_column)


def test_split_text_overlap():
    text = ". ".join(f"Sentence number {i} about Ni3S2 activity" for i in range(80)) + "."
    spans = split_text(text, 300, 80)
    assert len(spans) > 5
    assert all(e - s <= 300 for s, e in spans)
    assert any(spans[i + 1][0] < spans[i][1] for i in range(len(spans) - 1))  # overlap exists


def test_refs_and_locations():
    t = "η = 330 mV [223]. Figure 5 and Table 1 (main article, p. 5); Fig. S10 [27][28]"
    assert extract_refs(t) == ["223", "27", "28"]
    locs = extract_locations(t)
    assert "Table 1" in locs and "p. 5" in locs and any(x.startswith("Fig") for x in locs)


@pytest.mark.parametrize("text,expected", [
    ("Ni₃S₂ and NiS2 with RuO2", {"Ni3S2", "NiS2", "RuO2"}),
    ("Ni17S18 phase; NiFe-LDH", {"Ni17S18", "NiFe"}),
])
def test_formulas_found(text, expected):
    assert expected <= {f for f, _ in find_formulas(text)}


@pytest.mark.parametrize("text", ["OER HER XRD SEM TEM CV NF", "Ni2+ and Fe3+ ions", "space group P63/mmc", "Ni(II)"])
def test_formula_false_positives_rejected(text):
    assert not find_formulas(text)


def test_formula_class():
    assert formula_class("Ni3S2") == "Material"
    assert formula_class("NiCl2") == "ChemicalCompound"
    assert formula_class("KOH") == "ChemicalCompound"


def test_electrolyte_and_negation():
    assert find_electrolytes("tested in 1.0 M KOH and 1 M KOH + 0.5 M NaCl") == ["1 M KOH", "1 M KOH + 0.5 M NaCl"]
    assert find_electrolytes("No seawater or saline tests were reported") == []


def test_row2_extraction_exact(papers):
    p = papers[2]
    px = extract_paper(p, chunk_paper(p, 1000, 150))
    roles = {s.label: s.role for s in px.samples}
    assert roles["NiS"] == "reference" and roles["NiS@CNTs"] == "modified" and roles["RuO₂"] == "benchmark"
    ov = {(m.sample_label, m.value, m.current_density) for m in px.measurements if m.measurement_type == "overpotential"}
    assert {("NiS@CNTs", 330.0, 40.0), ("NiS", 340.0, 40.0), ("RuO₂", 260.0, 40.0)} <= ov
    tf = {(m.sample_label, m.value) for m in px.measurements if m.measurement_type == "tafel_slope"}
    assert {("NiS@CNTs", 47.0), ("NiS", 162.0)} <= tf
    m = next(m for m in px.measurements if m.sample_label == "NiS@CNTs" and m.value == 330.0)
    assert m.electrolyte == "1 M KOH" and m.source_text and m.chunk_id and m.excel_row == 2
    phases = [e for e in px.entities.values() if e.type == "CrystalPhase"]
    assert any(e.props["formula"] == "Ni17S18" and e.props["crystal_system"] == "hexagonal" for e in phases)
    assert not any(e.type == "ResearchTopic" and "seawater" in e.name for e in px.entities.values())


def test_slash_series_values_map_to_samples(papers):
    p = papers[195]
    px = extract_paper(p, chunk_paper(p, 1000, 150))
    got = {(m.sample_label, m.value) for m in px.measurements
           if m.measurement_type == "overpotential" and m.current_density == 10.0}
    assert {("NFS-0", 354.0), ("NFS-10", 294.0), ("NFS-15", 286.0), ("NFS-20", 290.0)} <= got


def test_relative_values_not_extracted_as_overpotentials(papers):
    # row 26: "167 mV ...; ~71 mV lower than Ni3S2, 21 mV lower than Ni3S2–Mo, 40 mV lower than Ni3S2–Fe"
    p = papers[26]
    px = extract_paper(p, chunk_paper(p, 1000, 150))
    vals = {m.value for m in px.measurements if m.measurement_type == "overpotential"}
    assert 167.0 in vals
    assert not vals & {71.0, 21.0}


def test_relationships_have_provenance_and_basis(papers):
    allowed = {"stated_in_inventory", "label_contains", "same_clause", "paper_level", "measurement_attribution",
               "provenance", "label_identity", "measurement_text", "paper_conditions_section"}
    for row in (2, 3, 195, 376):
        p = papers[row]
        chunks = chunk_paper(p, 1000, 150)
        g = build_paper_graph(p, extract_paper(p, chunks), chunks)
        node_ids = {n.id for n in g.nodes}
        for r in g.rels:
            assert r.props.get("basis") in allowed, r
            assert r.props["paper_id"] == p.paper_id
            assert r.src in node_ids and r.tgt in node_ids
        samples = [n for n in g.nodes if n.label == "Sample"]
        assert all(n.props["paper_id"] == p.paper_id for n in samples)  # paper-scoped


def test_samples_never_shared_between_papers(papers):
    a, b = papers[376], papers[377]  # duplicate-DOI pair
    sa = {s.id for s in extract_paper(a, chunk_paper(a, 1000, 150)).samples}
    sb = {s.id for s in extract_paper(b, chunk_paper(b, 1000, 150)).samples}
    assert sa and sb and not (sa & sb)
