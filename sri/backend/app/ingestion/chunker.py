"""Section-aware scientific chunking.

Each cell is already a semantic unit, so a chunk never crosses a
section. Long sections split on bullet/line/sentence boundaries with
overlap, never mid-formula or mid-reference.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.ingestion.normalizer import PaperRecord, sha256_text, stable_id
from app.ingestion.sections import label

REF_RX = re.compile(r"\[(\d{1,4})\]")
LOC_RX = re.compile(
    r"(?:Supplementary|Supporting)\s+(?:Information|Fig(?:ure)?\.?\s*S?\d+[a-z]?|Table\s*S?\d+)"
    r"|\bFig(?:ure)?s?\.?\s*S?\d+(?:\s*\([a-z](?:[-–,][a-z])*\))?[a-z]?(?:[-–]\d+)?"
    r"|\bTables?\s*S?\d+"
    r"|\bpp?\.\s*\d+(?:\s*[-–]\s*\d+)?"
    r"|§\s*\d+(?:\.\d+)*"
    r"|\bSI\b",
    re.I,
)
SENT_RX = re.compile(r"(?<=[.;])\s+(?=[A-Z“\"(\-•])")


@dataclass
class ChunkData:
    chunk_id: str
    paper_id: str
    section: str
    source_column: str
    excel_row: int
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    evidence_refs: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)
    content_hash: str = ""

    def embedding_text(self, title: str, doi: str | None) -> str:
        return f"Paper: {title}\nDOI: {doi or 'n/a'}\nSection: {label(self.section)}\n{self.text}"


def extract_refs(text: str) -> list[str]:
    return list(dict.fromkeys(REF_RX.findall(text)))


def extract_locations(text: str) -> list[str]:
    out = []
    for m in LOC_RX.finditer(text):
        s = re.sub(r"\s+", " ", m.group(0)).strip()
        if s not in out:
            out.append(s)
    return out[:40]


def _units(text: str) -> list[tuple[int, int]]:
    """Split points: lines first, then sentences."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for line in text.split("\n"):
        start = pos
        end = pos + len(line)
        pos = end + 1
        if not line.strip():
            continue
        last = start
        for m in SENT_RX.finditer(line):
            cut = start + m.start()
            spans.append((last, cut))
            last = start + m.end()
        spans.append((last, end))
    return spans


def split_text(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    if len(text) <= size:
        return [(0, len(text))]
    units = _units(text)
    # hard-split oversize units
    fixed: list[tuple[int, int]] = []
    for s, e in units:
        while e - s > size:
            cut = text.rfind(" ", s, s + size)
            cut = cut if cut > s + size // 2 else s + size
            fixed.append((s, cut))
            s = cut
        fixed.append((s, e))
    windows: list[tuple[int, int]] = []
    i = 0
    while i < len(fixed):
        start = fixed[i][0]
        j = i
        while j + 1 < len(fixed) and fixed[j + 1][1] - start <= size:
            j += 1
        end = fixed[j][1]
        windows.append((start, end))
        if j + 1 >= len(fixed):
            break
        # step back for overlap
        k = j + 1
        while k - 1 > i and end - fixed[k - 1][0] <= overlap:
            k -= 1
        i = k if k > i else j + 1
    return windows


def chunk_paper(paper: PaperRecord, size: int, overlap: int) -> list[ChunkData]:
    chunks: list[ChunkData] = []
    for f in paper.fields:
        for idx, (s, e) in enumerate(split_text(f.text, size, overlap)):
            piece = f.text[s:e].strip()
            if not piece:
                continue
            cid = stable_id("C", paper.paper_id, f.source_column, f.section, str(idx), n=16)
            chunks.append(ChunkData(
                chunk_id=cid, paper_id=paper.paper_id, section=f.section, source_column=f.source_column,
                excel_row=paper.excel_row, chunk_index=idx, text=piece, char_start=s, char_end=e,
                evidence_refs=extract_refs(piece), locations=extract_locations(piece),
                content_hash=sha256_text(paper.title, paper.doi or "", f.section, piece),
            ))
    return chunks
