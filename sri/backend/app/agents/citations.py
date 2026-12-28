"""Citation and numeric-grounding validation of generated answers."""
from __future__ import annotations

import re
from typing import Any

from sqlalchemy import select

from app.ingestion.normalizer import search_normalize
from app.models.database import session_scope
from app.models.paper import Chunk, Paper

NUM_RX = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
YEAR_RX = re.compile(r"^(19|20)\d\d$")


def _norm(t: str) -> str:
    t = search_normalize(t).replace("−", "-")
    return re.sub(r"\s+", " ", t)


def numbers(text: str) -> set[str]:
    out = set()
    for m in NUM_RX.finditer(_norm(text)):
        n = m.group(0).lstrip("-")
        if n in {"0", "1", "2", "3"} or YEAR_RX.match(n):
            continue  # trivial / years
        out.add(n)
    return out


def _num_in(n: str, text: str) -> bool:
    t = _norm(text)
    if re.search(rf"(?<![\d.]){re.escape(n)}(?![\d])", t):
        return True
    if "." in n:  # 330.0 vs 330
        base = n.rstrip("0").rstrip(".")
        return bool(re.search(rf"(?<![\d.]){re.escape(base)}(?![\d.])", t))
    return False


def resolve_records(chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Confirm cited chunks resolve to real DB records."""
    if not chunk_ids:
        return {}
    with session_scope() as s:
        rows = s.execute(select(Chunk.chunk_id, Paper.paper_id, Paper.title, Paper.doi, Paper.excel_row)
                         .join(Paper, Paper.paper_id == Chunk.paper_id).where(Chunk.chunk_id.in_(chunk_ids))).all()
    return {r[0]: {"paper_id": r[1], "title": r[2], "doi": r[3], "excel_row": r[4]} for r in rows}


def validate_answer(answer: dict[str, Any], blocks: list[dict[str, Any]], full_text: dict[str, str]) -> dict[str, Any]:
    """Return verdict + per-claim flags. full_text: block id -> full original chunk text."""
    ids = {b["id"] for b in blocks}
    records = resolve_records([b["chunk_id"] for b in blocks])
    unresolved = [b["id"] for b in blocks if b["chunk_id"] not in records]
    all_text = " ".join(full_text.values())

    claims_out = []
    supported = 0
    issues: list[str] = []
    for c in answer.get("claims", []):
        cited = [e for e in c.get("evidence_ids", []) if e in ids and e not in unresolved]
        bad_ids = [e for e in c.get("evidence_ids", []) if e not in ids]
        cited_text = " ".join(full_text.get(e, "") for e in cited)
        missing = sorted(n for n in numbers(c.get("claim", "")) if not _num_in(n, cited_text))
        ok = bool(cited) and not missing
        reason = None
        if not cited:
            reason = "no valid evidence id" + (f" (unknown: {', '.join(bad_ids)})" if bad_ids else "")
        elif missing:
            reason = f"number(s) not found in cited evidence: {', '.join(missing)}"
        if ok:
            supported += 1
        else:
            issues.append(f"Claim '{c.get('claim', '')[:120]}': {reason}")
        claims_out.append({**c, "evidence_ids": cited, "verified": ok, "issue": reason})

    rows_out = []
    for r in answer.get("comparison_table", []):
        eid = r.get("evidence_id")
        txt = full_text.get(eid, "")
        val_nums = set(NUM_RX.findall(_norm(str(r.get("value", "")))))
        val_ok = bool(txt) and bool(val_nums) and all(_num_in(n.lstrip("-"), txt) for n in val_nums)
        rows_out.append({**r, "verified": bool(eid in ids and val_ok)})
        if not (eid in ids and val_ok):
            issues.append(f"Table row {r.get('sample')} {r.get('value')}: value not found in {eid}")

    da_missing = sorted(n for n in numbers(answer.get("direct_answer", "")) if not _num_in(n, all_text))
    if da_missing:
        issues.append(f"Direct answer number(s) not in evidence: {', '.join(da_missing)}")
    ex_missing = sorted(n for n in numbers(answer.get("explanation", "")) if not _num_in(n, all_text))
    if ex_missing:
        issues.append(f"Explanation number(s) not in evidence: {', '.join(ex_missing)}")

    total = len(claims_out)
    coverage = (supported / total) if total else 0.0
    status = answer.get("status", "answered")
    if status == "insufficient_evidence":
        verdict = "insufficient"
    elif total == 0:
        verdict = "insufficient"
        issues.append("Answer contains no cited claims")
    elif coverage == 1.0 and not da_missing and not ex_missing and all(r["verified"] for r in rows_out):
        verdict = "verified"
    elif coverage >= 0.5 and not da_missing:
        verdict = "partially_verified"
    else:
        verdict = "failed"
    return {"verdict": verdict, "claims": claims_out, "comparison_table": rows_out, "coverage": round(coverage, 3),
            "supported_claims": supported, "total_claims": total, "issues": issues,
            "unresolved_citations": unresolved, "records": records,
            "direct_answer_unverified_numbers": da_missing, "explanation_unverified_numbers": ex_missing}
