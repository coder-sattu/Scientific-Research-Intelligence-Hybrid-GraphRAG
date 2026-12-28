"""Workbook/record validation and the data-quality part of the report."""
from __future__ import annotations

from collections import Counter
from typing import Any

from app.ingestion.excel_loader import RawWorkbook
from app.ingestion.normalizer import ColumnRoles, PaperRecord
from app.ingestion.sections import label


def validate(wb: RawWorkbook, papers: list[PaperRecord], cols: ColumnRoles) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    missing_title = [p.excel_row for p in papers if not p.title]
    missing_doi = [p.excel_row for p in papers if not p.doi]
    if missing_title:
        warnings.append(f"{len(missing_title)} row(s) without a paper title")
    if missing_doi:
        warnings.append(f"{len(missing_doi)} row(s) without a DOI")

    non_null: dict[str, int] = {}
    for h in wb.headers:
        non_null[h] = sum(1 for r in wb.records if r.values.get(h) not in (None, ""))
    missing_by_col = {h: len(wb.records) - n for h, n in non_null.items()}

    dup_groups: dict[str, list[dict[str, Any]]] = {}
    for p in papers:
        if p.duplicate_doi and p.doi_normalized:
            dup_groups.setdefault(p.doi_normalized, []).append(
                {"paper_id": p.paper_id, "excel_row": p.excel_row, "sr_no": p.sr_no, "title": p.title})
    for doi, g in dup_groups.items():
        titles = {x["title"].casefold() for x in g}
        warnings.append(
            f"DOI {doi} appears in {len(g)} rows "
            + ("with DIFFERENT titles (likely a DOI data-entry error; kept as separate papers)"
               if len(titles) > 1 else "with the same title (kept as separate records)"))

    layouts = Counter(p.layout.layout for p in papers)
    low_conf = [{"excel_row": p.excel_row, "layout": p.layout.layout, "confidence": p.layout.confidence,
                 "notes": p.layout.notes} for p in papers if p.layout.confidence < 0.8]
    mismatched: Counter[str] = Counter()
    for p in papers:
        for f in p.fields:
            if f.section not in ("summary", "unclassified") and not _header_agrees(f.source_column, f.section):
                mismatched[f"{f.source_column} → {label(f.section)}"] += 1

    unnamed_cols = [h for h in wb.headers if h.lower().startswith("unnamed")]
    unnamed_report = {h: {"non_null": non_null.get(h, 0),
                          "resolved_as": dict(Counter(
                              next((f.section for f in p.fields if f.source_column == h), "empty")
                              for p in papers))} for h in unnamed_cols}

    if len(papers) == 0:
        errors.append("No data rows found")

    return {
        "file": wb.path,
        "sheet": wb.sheet_name,
        "sheets_available": wb.sheet_names,
        "file_sha256": wb.file_sha256,
        "total_rows_including_header": wb.total_rows,
        "rows_detected": len(wb.records),
        "blank_rows_skipped": wb.blank_rows,
        "valid_records": len(papers) - len(missing_title),
        "columns": wb.headers,
        "column_count": len(wb.headers),
        "column_roles": {"sr_no": cols.sr_no, "paper": cols.paper, "doi": cols.doi, "content": cols.content},
        "populated_doi": sum(1 for p in papers if p.doi),
        "unique_doi": len({p.doi_normalized for p in papers if p.doi_normalized}),
        "duplicate_doi_groups": dup_groups,
        "missing_values_by_column": missing_by_col,
        "missing_title_rows": missing_title,
        "missing_doi_rows": missing_doi,
        "layouts": dict(layouts),
        "low_confidence_layout_rows": low_conf,
        "header_content_mismatches": dict(mismatched.most_common()),
        "unnamed_columns": unnamed_report,
        "errors": errors,
        "warnings": warnings,
    }


def _header_agrees(header: str, section: str) -> bool:
    from app.ingestion.sections import match_header
    role = match_header(header) or ""
    return role == f"h_{section}"
