"""Text normalization, per-row layout resolution and paper records."""
from __future__ import annotations

import hashlib
import itertools
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from app.ingestion.excel_loader import RawRecord, RawWorkbook
from app.ingestion.sections import CONTENT_ROLE_ORDER, match_header

SUB_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉ₓ⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789x0123456789-+")
DASHES = str.maketrans({"−": "-", "–": "-", "—": "-", "‐": "-", "‑": "-"})


def clean_text(value: Any) -> str:
    """NFC + whitespace cleanup; keeps scientific symbols as written."""
    if value is None:
        return ""
    s = str(value)
    s = unicodedata.normalize("NFC", s)
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ").replace("​", "")
    s = re.sub(r"[ \t\f\v]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def search_normalize(s: str) -> str:
    """Matching form: subscripts→digits, unified dashes, casefold."""
    s = unicodedata.normalize("NFKC", s.translate(SUB_MAP).translate(DASHES))
    return s.casefold()


def compact_key(s: str) -> str:
    return re.sub(r"[^a-z0-9@+]", "", search_normalize(s))


def normalize_doi(doi: str | None) -> str | None:
    if not doi:
        return None
    d = clean_text(doi).lower()
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", d)
    d = re.sub(r"^doi:\s*", "", d)
    return d.strip().rstrip(".") or None


def stable_id(prefix: str, *parts: str, n: int = 12) -> str:
    h = hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:n]
    return f"{prefix}{h}"


def sha256_text(*parts: str) -> str:
    return hashlib.sha256("␞".join(parts).encode("utf-8")).hexdigest()


# Layout scoring
def _score_identity(t: str, title: str, doi: str | None) -> float:
    sc = 0.0
    if re.match(r'^\s*[“"]', t):
        sc += 3
    if "objective" in t.lower():
        sc += 2
    nt = compact_key(title)[:40]
    if nt and nt in compact_key(t):
        sc += 4
    if doi and doi.lower() in t.lower():
        sc += 2
    return sc * 2


def _score_phases(t: str) -> float:
    return float(len(re.findall(
        r"XRD|JCPDS|PDF ?#|PDF[- ]?\d|phase|crystal|polymorph|hexagonal|cubic|rhombohedral|lattice|indexed", t, re.I)))


def _score_samples(t: str) -> float:
    return float(len(re.findall(
        r"reference|control|benchmark|optimi[sz]ed|author|comparator|role|modified|unmodified|host", t, re.I)))


SCORERS = {"article_identity": None, "phases": _score_phases, "sample_inventory": _score_samples}
TAIL = ["doping", "components", "preparation", "oer_conditions", "oer_activity",
        "durability", "comparisons", "evidence_locations"]
_DOPING_RX = re.compile(r"dop|substitut|incorporat|not applicable|no intentional|no explicit", re.I)
_EVID_RX = re.compile(r"main article|p\.\s?\d|pp\.|Fig|unresolved|Supporting", re.I)


@dataclass
class LayoutResult:
    layout: str
    confidence: float
    mapping: dict[str, str]  # source column -> section
    notes: list[str] = field(default_factory=list)


def resolve_layout(content_cols: list[str], texts: dict[str, str], title: str, doi: str | None) -> LayoutResult:
    """Assign each content column of one row to a canonical section."""
    n = len(content_cols)
    last_filled = bool(texts.get(content_cols[-1])) if n else False
    if n != 12:
        return _header_fallback(content_cols, f"expected 12 content columns, found {n}")

    shifted = last_filled
    head = content_cols[1:4] if shifted else content_cols[0:3]
    tail_cols = content_cols[4:12] if shifted else content_cols[3:11]

    best: tuple[float, tuple[str, ...]] | None = None
    ranked: list[float] = []
    for perm in itertools.permutations(["article_identity", "sample_inventory", "phases"]):
        sc = 0.0
        for col, sec in zip(head, perm):
            t = texts.get(col, "")
            sc += _score_identity(t, title, doi) if sec == "article_identity" else SCORERS[sec](t)
        ranked.append(sc)
        if best is None or sc > best[0]:
            best = (sc, perm)
    assert best is not None
    ranked.sort(reverse=True)
    margin = ranked[0] - ranked[1]

    mapping: dict[str, str] = {}
    if shifted:
        mapping[content_cols[0]] = "summary"
    else:
        mapping[content_cols[11]] = "_empty"
    for col, sec in zip(head, best[1]):
        mapping[col] = sec
    for col, sec in zip(tail_cols, TAIL):
        mapping[col] = sec

    notes: list[str] = []
    conf = 1.0 if margin >= 2 else 0.6
    if not _DOPING_RX.search(texts.get(tail_cols[0], "")):
        notes.append("doping column did not match doping vocabulary")
        conf -= 0.2
    if not _EVID_RX.search(texts.get(tail_cols[-1], "")):
        notes.append("evidence column did not match evidence vocabulary")
        conf -= 0.2
    if margin < 2:
        notes.append(f"low head-permutation margin ({margin:.1f})")

    order = {"article_identity": "I", "sample_inventory": "S", "phases": "P"}
    tag = "".join(order[s] for s in best[1])
    name = ("shifted_" if shifted else "standard_") + tag
    return LayoutResult(layout=name, confidence=max(conf, 0.1), mapping=mapping, notes=notes)


def _header_fallback(content_cols: list[str], note: str) -> LayoutResult:
    mapping: dict[str, str] = {}
    for col in content_cols:
        role = match_header(col) or "unnamed"
        mapping[col] = role[2:] if role.startswith("h_") else "unclassified"
    return LayoutResult(layout="header_based", confidence=0.5, mapping=mapping, notes=[note])


@dataclass
class PaperField:
    section: str
    source_column: str
    text: str


@dataclass
class PaperRecord:
    paper_id: str
    sr_no: str | None
    excel_row: int
    title: str
    doi: str | None
    doi_normalized: str | None
    layout: LayoutResult
    fields: list[PaperField]
    raw_row: dict[str, Any]
    empty_fields: list[str]
    content_hash: str
    duplicate_doi: bool = False
    duplicate_group: list[str] = field(default_factory=list)

    def section_text(self, section: str) -> str:
        return "\n".join(f.text for f in self.fields if f.section == section and f.text)

    def field_for(self, section: str) -> PaperField | None:
        return next((f for f in self.fields if f.section == section), None)


@dataclass
class ColumnRoles:
    sr_no: str | None
    paper: str
    doi: str
    content: list[str]


def detect_columns(headers: list[str]) -> ColumnRoles:
    roles: dict[str, str] = {}
    content: list[str] = []
    for h in headers:
        r = match_header(h)
        if r in ("sr_no", "paper", "doi") and r not in roles:
            roles[r] = h
        else:
            content.append(h)
    missing = [r for r in ("paper", "doi") if r not in roles]
    if missing:
        raise ValueError(f"Required column(s) not found by header: {missing}. Headers: {headers}")
    # keep physical order
    return ColumnRoles(sr_no=roles.get("sr_no"), paper=roles["paper"], doi=roles["doi"], content=content)


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    return str(v)


def normalize_record(rec: RawRecord, cols: ColumnRoles) -> PaperRecord:
    title = clean_text(rec.values.get(cols.paper))
    doi_raw = clean_text(rec.values.get(cols.doi)) or None
    doi_norm = normalize_doi(doi_raw)
    sr = rec.values.get(cols.sr_no) if cols.sr_no else None
    sr_no = None if sr is None else (str(int(sr)) if isinstance(sr, float) and sr.is_integer() else str(sr))
    texts = {c: clean_text(rec.values.get(c)) for c in cols.content}
    layout = resolve_layout(cols.content, texts, title, doi_raw)
    fields: list[PaperField] = []
    empty: list[str] = []
    for c in cols.content:
        sec = layout.mapping.get(c, "unclassified")
        if not texts[c]:
            if sec != "_empty":
                empty.append(c)
            continue
        fields.append(PaperField(section=sec if sec != "_empty" else "unclassified", source_column=c, text=texts[c]))
    pid = stable_id("P", doi_norm or "", compact_key(title))
    chash = sha256_text(title, doi_raw or "", *[f"{f.source_column}={f.text}" for f in fields])
    return PaperRecord(
        paper_id=pid, sr_no=sr_no, excel_row=rec.excel_row, title=title, doi=doi_raw,
        doi_normalized=doi_norm, layout=layout, fields=fields,
        raw_row={k: _jsonable(v) for k, v in rec.values.items()},
        empty_fields=empty, content_hash=chash,
    )


def normalize_workbook(wb: RawWorkbook) -> tuple[list[PaperRecord], ColumnRoles]:
    cols = detect_columns(wb.headers)
    papers = [normalize_record(r, cols) for r in wb.records]
    # paper_id collision guard (same DOI+title twice)
    seen: dict[str, int] = {}
    for p in papers:
        if p.paper_id in seen:
            p.paper_id = stable_id("P", p.doi_normalized or "", compact_key(p.title), str(p.excel_row))
        seen[p.paper_id] = p.excel_row
    # duplicate DOI flagging (never merged)
    groups: dict[str, list[PaperRecord]] = {}
    for p in papers:
        if p.doi_normalized:
            groups.setdefault(p.doi_normalized, []).append(p)
    for g in groups.values():
        if len(g) > 1:
            ids = [p.paper_id for p in g]
            for p in g:
                p.duplicate_doi = True
                p.duplicate_group = [i for i in ids if i != p.paper_id]
    return papers, cols
