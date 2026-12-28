"""Excel loading, header detection, Unnamed column, duplicates, normalization, layout resolution."""
from __future__ import annotations

import openpyxl
import pytest

from app.ingestion.excel_loader import ExcelLoadError, load_workbook
from app.ingestion.normalizer import clean_text, detect_columns, normalize_doi, normalize_workbook, search_normalize
from app.ingestion.validator import validate


def test_real_workbook_counts(real_xlsx):
    wb = load_workbook(real_xlsx)
    assert wb.total_rows == 414
    assert len(wb.records) == 413
    assert len(wb.headers) == 15
    papers, cols = normalize_workbook(wb)
    rep = validate(wb, papers, cols)
    assert rep["populated_doi"] == 413
    assert rep["unique_doi"] == 412
    assert rep["valid_records"] == 413
    assert len({p.paper_id for p in papers}) == 413  # duplicates never merged


def test_header_detection_by_text_not_position(real_xlsx, tmp_path):
    src = openpyxl.load_workbook(real_xlsx)["Sheet1"]
    rows = [[c.value for c in r] for r in src.iter_rows(min_row=1, max_row=4)]
    order = [3, 1, 0] + list(range(2, 3)) + list(range(4, 15))  # DOI and Paper moved
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    for r in rows:
        ws.append([r[i] for i in order])
    p = tmp_path / "shuffled.xlsx"
    wb.save(p)
    cols = detect_columns(load_workbook(p).headers)
    assert cols.paper == "Paper" and cols.doi == "DOI" and cols.sr_no == "Sr No."


def test_unnamed_column_preserved_and_resolved(real_xlsx):
    wb = load_workbook(real_xlsx)
    papers, cols = normalize_workbook(wb)
    assert "Unnamed: 12" in wb.headers
    with_u = [p for p in papers if any(f.source_column == "Unnamed: 12" for f in p.fields)]
    assert len(with_u) == 98
    assert all(p.layout.layout.startswith("shifted_") for p in with_u)
    for p in with_u:
        f = next(f for f in p.fields if f.source_column == "Unnamed: 12")
        assert f.section == "evidence_locations" and f.text
        assert p.raw_row["Unnamed: 12"]  # original value kept verbatim


def test_no_populated_cell_discarded(real_xlsx):
    wb = load_workbook(real_xlsx)
    papers, cols = normalize_workbook(wb)
    content = set(cols.content)
    for rec, p in zip(wb.records, papers):
        populated = {h for h in content if rec.values.get(h) not in (None, "")}
        assert populated == {f.source_column for f in p.fields}


def test_duplicate_doi_flagged_not_merged(real_xlsx):
    papers, _ = normalize_workbook(load_workbook(real_xlsx))
    dups = [p for p in papers if p.duplicate_doi]
    assert len(dups) == 2
    assert dups[0].doi_normalized == dups[1].doi_normalized == "10.1039/d3cy01556d"
    assert dups[0].paper_id != dups[1].paper_id
    assert dups[0].duplicate_group == [dups[1].paper_id]


def test_layouts_resolved_with_confidence(real_xlsx):
    papers, _ = normalize_workbook(load_workbook(real_xlsx))
    from collections import Counter
    c = Counter(p.layout.layout for p in papers)
    assert c == {"standard_ISP": 220, "standard_SPI": 95, "shifted_ISP": 98}
    assert all(p.layout.confidence >= 0.8 for p in papers)
    row2 = next(p for p in papers if p.excel_row == 2)
    ident = row2.field_for("article_identity")
    assert ident.source_column == "Complete sample Inventory and roles"  # header mislabels content
    assert "Multi-walled carbon nanotubes" in ident.text


def test_stable_ids_across_loads(real_xlsx):
    a, _ = normalize_workbook(load_workbook(real_xlsx))
    b, _ = normalize_workbook(load_workbook(real_xlsx))
    assert [p.paper_id for p in a] == [p.paper_id for p in b]
    assert [p.content_hash for p in a] == [p.content_hash for p in b]


def test_normalization_preserves_terminology():
    s = clean_text("  NiS₂  at 10 mA cm⁻²\r\n\r\n\r\n η = 330 mV  ")
    assert s == "NiS₂ at 10 mA cm⁻²\n\nη = 330 mV"
    assert search_normalize("Ni₃S₂ −") == "ni3s2 -"
    assert normalize_doi("https://doi.org/10.1016/J.X.2024.1.") == "10.1016/j.x.2024.1"


def test_missing_file_and_sheet(tmp_path, real_xlsx):
    with pytest.raises(ExcelLoadError):
        load_workbook(tmp_path / "nope.xlsx")
    with pytest.raises(ExcelLoadError):
        load_workbook(real_xlsx, "NoSuchSheet")
