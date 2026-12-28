"""Chat orchestration: run the LangGraph workflow, build cited responses, persist history."""
from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any, Iterator

from sqlalchemy import select

from app.agents.prompts import INSUFFICIENT
from app.agents.state import merge_dicts
from app.agents.workflow import build_workflow
from app.core.hardware import get_hardware_manager
from app.core.model_registry import EMBEDDER, RERANKER
from app.models.app_tables import Conversation, Message, QueryLog
from app.models.database import session_scope

log = logging.getLogger(__name__)
_REDUCED = {"results": merge_dicts, "traces": merge_dicts, "graph_paths": merge_dicts, "tokens": merge_dicts,
            "timings": merge_dicts, "measurements": lambda a, b: (a or []) + (b or []),
            "errors": lambda a, b: (a or []) + (b or [])}
STATUS_TEXT = {
    "verified": "All claims verified against cited evidence.",
    "partially_verified": "Some claims could not be verified and were removed; see limitations.",
    "insufficient_evidence": INSUFFICIENT,
    "llm_error": "Answer generation failed; no answer was produced. Retrieved evidence is shown for inspection.",
    "retrieval_only": "Retrieval-only mode: no answer generated.",
}


def _apply(state: dict[str, Any], update: dict[str, Any]) -> None:
    for k, v in (update or {}).items():
        state[k] = _REDUCED[k](state.get(k), v) if k in _REDUCED else v


def _history(conversation_id: str | None) -> list[dict[str, str]]:
    if not conversation_id:
        return []
    with session_scope() as s:
        rows = s.execute(select(Message).where(Message.conversation_id == conversation_id)
                         .order_by(Message.id.desc()).limit(6)).scalars().all()
        return [{"role": m.role, "content": m.content} for m in reversed(rows)]


def build_response(state: dict[str, Any], question: str, elapsed_ms: int) -> dict[str, Any]:
    status = state.get("status") or "insufficient_evidence"
    plan = state.get("plan") or {}
    blocks = state.get("context_blocks") or []
    val = state.get("validation") or {}
    ans = state.get("answer") or {}
    ev_by_block = {b["id"]: b for b in blocks}
    evidence = {e["chunk_id"]: e for e in state.get("evidence") or []}

    # citations numbered in order of first use
    order: list[str] = []
    claims = val.get("claims") or []
    rows = val.get("comparison_table") or []
    if status in ("verified", "partially_verified"):
        for c in claims:
            if c.get("verified"):
                for e in c["evidence_ids"]:
                    if e not in order:
                        order.append(e)
        for r in rows:
            if r.get("verified") and r.get("evidence_id") not in order:
                order.append(r["evidence_id"])
    num = {e: i + 1 for i, e in enumerate(order)}
    citations = []
    for e in order:
        b = ev_by_block.get(e)
        if not b:
            continue
        ev = evidence.get(b["chunk_id"], {})
        citations.append({"n": num[e], "block": e, "chunk_id": b["chunk_id"], "paper_id": ev.get("paper_id"),
                          "title": ev.get("title"), "doi": ev.get("doi"), "section": ev.get("section_label"),
                          "excel_row": ev.get("excel_row"), "source_column": ev.get("source_column"),
                          "evidence_refs": ev.get("evidence_refs", []), "locations": ev.get("locations", []),
                          "excerpt": (b.get("text") or "")[:700]})

    def cite(ids: list[str]) -> str:
        return "".join(f"[{num[i]}]" for i in ids if i in num)

    md: list[str] = []
    out_claims, removed = [], []
    if status in ("verified", "partially_verified"):
        md.append(ans.get("direct_answer", "").strip())
        if ans.get("explanation"):
            md.append(ans["explanation"].strip())
        md.append("**Evidence**")
        for c in claims:
            if c.get("verified"):
                tag = {"reported_result": "reported result", "author_interpretation": "author interpretation",
                       "system_inference": "system inference"}[c["statement_type"]]
                md.append(f"- {c['claim']} {cite(c['evidence_ids'])} — *{tag}*")
                out_claims.append({**c, "citation_numbers": [num[i] for i in c["evidence_ids"] if i in num]})
            else:
                removed.append(c)
        if ans.get("conflicts"):
            md.append("**Conflicting or inconsistent evidence**")
            md += [f"- {x}" for x in ans["conflicts"]]
    else:
        md.append(STATUS_TEXT.get(status, INSUFFICIENT))
        if status == "llm_error" and state.get("errors"):
            md.append(f"Reason: {state['errors'][0]}")

    limitations = list(ans.get("limitations") or []) if status in ("verified", "partially_verified") else []
    if removed:
        limitations.append(f"{len(removed)} claim(s) removed because they could not be verified against the cited "
                           "evidence: " + "; ".join(c["claim"][:100] for c in removed[:5]))
    if limitations:
        md.append("**Limitations**")
        md += [f"- {x}" for x in limitations]

    table = [{**r, "citation_number": num.get(r["evidence_id"])} for r in rows if r.get("verified")] \
        if status in ("verified", "partially_verified") else []
    traces = state.get("traces") or {}
    results = state.get("results") or {}
    hw = get_hardware_manager().config
    return {
        "status": status,
        "status_text": STATUS_TEXT.get(status, ""),
        "answer_markdown": "\n\n".join(x for x in md if x),
        "direct_answer": ans.get("direct_answer") if status in ("verified", "partially_verified") else
        (INSUFFICIENT if status == "insufficient_evidence" else None),
        "claims": out_claims,
        "removed_claims": removed,
        "comparison_table": table,
        "conflicts": ans.get("conflicts", []) if status in ("verified", "partially_verified") else [],
        "limitations": limitations,
        "citations": citations,
        "evidence": list(evidence.values()),
        "measurements": (state.get("measurements") or [])[:30],
        "graph": {"linked_entities": (traces.get("graph") or {}).get("linked_entities", {}),
                  "paths": {k: v for k, v in (state.get("graph_paths") or {}).items() if k in evidence},
                  "backend": (traces.get("graph") or {}).get("backend")},
        "retrieval": {
            "query_type": plan.get("query_type"), "secondary_types": plan.get("secondary_types"),
            "strategies": plan.get("strategies"), "weights": plan.get("weights"), "reasons": plan.get("reasons"),
            "sub_questions": state.get("sub_questions") or [], "retrieval_query": state.get("retrieval_query"),
            "counts": {k: len(v) for k, v in results.items()}, "traces": traces,
            "timings_ms": state.get("timings") or {},
        },
        "validation": {k: val.get(k) for k in ("verdict", "coverage", "supported_claims", "total_claims", "issues",
                                               "unresolved_citations")},
        "evidence_coverage": val.get("coverage"),
        "iterations": state.get("iterations", 0),
        "tokens": state.get("tokens") or {},
        "errors": state.get("errors") or [],
        "hardware": {"active_mode": hw.active_mode, "device": hw.device,
                     "embedder_loaded": EMBEDDER.loaded, "reranker_loaded": RERANKER.loaded},
        "elapsed_ms": elapsed_ms,
        "question": question,
    }


def _persist(question: str, resp: dict[str, Any], conversation_id: str | None) -> str:
    with session_scope() as s:
        conv = s.get(Conversation, conversation_id) if conversation_id else None
        if conv is None:
            conv = Conversation(conversation_id=conversation_id or "conv_" + uuid.uuid4().hex[:12],
                                title=question[:80])
            s.add(conv)
            s.flush()
        s.add(Message(conversation_id=conv.conversation_id, role="user", content=question, payload={}))
        s.add(Message(conversation_id=conv.conversation_id, role="assistant",
                      content=resp.get("direct_answer") or resp.get("status_text") or "", payload=resp))
        r = resp["retrieval"]
        t = r.get("timings_ms") or {}
        s.add(QueryLog(question=question[:2000], query_type=r.get("query_type") or "unknown",
                       strategy=r.get("strategies") or [], status=resp["status"],
                       retrieval_ms=sum(t.get(k, 0) for k in ("vector", "keyword", "graph", "measurement", "rerank")),
                       total_ms=resp["elapsed_ms"], n_evidence=len(resp.get("evidence") or [])))
        return conv.conversation_id


def initial_state(question: str, conversation_id: str | None, options: dict[str, Any] | None) -> dict[str, Any]:
    return {"question": question, "history": _history(conversation_id), "options": options or {},
            "results": {}, "traces": {}, "graph_paths": {}, "measurements": [], "errors": [], "timings": {},
            "tokens": {}}


def ask(question: str, conversation_id: str | None = None, options: dict[str, Any] | None = None,
        persist: bool = True) -> dict[str, Any]:
    t = time.perf_counter()
    state = build_workflow().invoke(initial_state(question, conversation_id, options), {"recursion_limit": 40})
    resp = build_response(state, question, int((time.perf_counter() - t) * 1000))
    if persist:
        resp["conversation_id"] = _persist(question, resp, conversation_id)
    return resp


STAGE_LABELS = {
    "query_analyzer": "Analyzing question", "query_planner": "Planning retrieval",
    "retrieval_router": "Routing retrieval", "vector_search": "Vector search (FAISS)",
    "keyword_search": "Keyword search (BM25)", "graph_search": "Graph traversal",
    "measurement_search": "Structured measurement lookup", "result_fusion": "Fusing results (RRF)",
    "reranker": "Cross-encoder reranking", "evidence_selector": "Selecting evidence",
    "context_compressor": "Compressing context", "answer_generator": "Generating answer (Gemini)",
    "citation_validator": "Validating citations", "finalize": "Finalizing", "explain_limitation": "Finalizing",
}


def ask_stream(question: str, conversation_id: str | None = None,
               options: dict[str, Any] | None = None) -> Iterator[str]:
    """Server-sent events: one 'stage' event per workflow node, then 'final'."""
    t = time.perf_counter()
    state = initial_state(question, conversation_id, options)
    try:
        for upd in build_workflow().stream(dict(state), {"recursion_limit": 40}, stream_mode="updates"):
            for node, delta in upd.items():
                _apply(state, delta or {})
                info: dict[str, Any] = {"node": node, "label": STAGE_LABELS.get(node, node)}
                if node == "query_analyzer":
                    info["query_type"] = state["plan"]["query_type"]
                    info["strategies"] = state["plan"]["strategies"]
                if node in ("vector_search", "keyword_search", "graph_search", "measurement_search"):
                    key = node.split("_")[0]
                    info["hits"] = len((state.get("results") or {}).get(key, []))
                if node == "evidence_selector":
                    info["selected"] = len(state.get("evidence") or [])
                if node == "citation_validator":
                    info["verdict"] = (state.get("validation") or {}).get("verdict")
                yield f"event: stage\ndata: {json.dumps(info)}\n\n"
        resp = build_response(state, question, int((time.perf_counter() - t) * 1000))
        resp["conversation_id"] = _persist(question, resp, conversation_id)
        yield f"event: final\ndata: {json.dumps(resp, default=str)}\n\n"
    except Exception as exc:
        log.exception("chat stream failed")
        yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"
