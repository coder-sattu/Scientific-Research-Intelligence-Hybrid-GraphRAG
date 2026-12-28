"""Load the workbook exactly as stored (no type coercion, no row loss)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl


class ExcelLoadError(ValueError):
    pass


@dataclass
class RawRecord:
    excel_row: int  # 1-based sheet row
    values: dict[str, Any]  # header -> raw value


@dataclass
class RawWorkbook:
    path: str
    sheet_name: str
    sheet_names: list[str]
    headers: list[str]
    header_row: int
    records: list[RawRecord]
    total_rows: int  # incl. header
    file_sha256: str
    blank_rows: list[int] = field(default_factory=list)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_workbook(path: str | Path, sheet_name: str = "Sheet1") -> RawWorkbook:
    p = Path(path)
    if not p.exists():
        raise ExcelLoadError(f"Excel file not found: {p}")
    try:
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    except Exception as exc:
        raise ExcelLoadError(f"Cannot open workbook {p.name}: {exc}") from exc
    try:
        names = list(wb.sheetnames)
        if sheet_name not in names:
            raise ExcelLoadError(f"Worksheet '{sheet_name}' not found; available: {names}")
        ws = wb[sheet_name]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()
    if not rows:
        raise ExcelLoadError("Worksheet is empty")

    raw_headers = list(rows[0])
    headers: list[str] = []
    seen: dict[str, int] = {}
    for idx, h in enumerate(raw_headers):
        # pandas-style blank names
        name = str(h).strip() if h is not None and str(h).strip() else f"Unnamed: {idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}.{seen[name]}"
        else:
            seen[name] = 0
        headers.append(name)

    records: list[RawRecord] = []
    blanks: list[int] = []
    for i, row in enumerate(rows[1:], start=2):
        vals = {headers[j]: (row[j] if j < len(row) else None) for j in range(len(headers))}
        if all(v is None or (isinstance(v, str) and not v.strip()) for v in vals.values()):
            blanks.append(i)
            continue
        records.append(RawRecord(excel_row=i, values=vals))

    return RawWorkbook(
        path=str(p), sheet_name=sheet_name, sheet_names=names, headers=headers, header_row=1,
        records=records, total_rows=len(rows), file_sha256=file_sha256(p), blank_rows=blanks,
    )

