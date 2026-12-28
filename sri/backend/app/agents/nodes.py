"""LangGraph node implementations."""
from __future__ import annotations

import logging
import re
import time
from typing import Any

from app.agents import prompts
from app.agents.citations import validate_answer
from app.agents.router import QueryPlan, analyze
from app.agents.state import ResearchState
from app.core.config import get_settings
from app.llm.gemini_client import GeminiError, get_gemini
from app.llm.schemas import AnswerSchema, SubQuestions
from app.retrieval import hybrid_retriever as HR
from app.retrieval.context_compressor import compress, render_context
from app.retrieval.evidence_selector import select_evidence

log = logging.getLogger(__name__)
FOLLOWUP_RX = re.compile(r"\b(it|its|they|them|their|this|that|these|those|the same|above|previous|former|latter)\b", re.I)


def _ms(t: float) -> int:
    return int((time.perf_counter() - t) * 1000)


def _plan(state: ResearchState) -> QueryPlan:
    return QueryPlan(**state["plan"])


def query_analyzer(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    s = get_settings()
    q = state["question"].strip()
    rq = q
    hist = state.get("history") or []
    if hist and (len(q.split()) <= 12 and FOLLOWUP_RX.search(q)):
        last_q = next((h["content"] for h in reversed(hist) if h.get("role") == "user"), "")
        rq = f"{last_q} {q}".strip()
    plan = analyze(rq, s.RETRIEVAL_TOP_K, s.RERANK_TOP_K)
    opts = state.get("options") or {}
    if opts.get("strategies"):  # evaluation override
        plan.strategies = list(opts["strategies"])
        plan.weights = {k: plan.weights.get(k, 1.0) for k in plan.strategies}
    return {"plan": plan.__dict__, "retrieval_query": rq, "iterations": 0, "timings": {"analyze": _ms(t)}}


def query_planner(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    subs: list[str] = []
    gem = get_gemini()
    if plan.needs_decomposition and gem.configured and not (state.get("options") or {}).get("no_llm"):
        try:
            res, usage = gem.generate_json(prompts.DECOMPOSE.format(question=state["retrieval_query"]), SubQuestions,
                                           purpose="decomposition", temperature=0.0, max_output_tokens=512)
            subs = [x.strip() for x in res.sub_questions if x.strip()][:3]
            return {"sub_questions": subs, "tokens": {"decomposition": usage.total_tokens},
                    "timings": {"plan": _ms(t)}}
        except GeminiError as exc:
            return {"sub_questions": [], "errors": [f"decomposition skipped: {exc.user_message}"],
                    "timings": {"plan": _ms(t)}}
    return {"sub_questions": subs, "timings": {"plan": _ms(t)}}


def retrieval_router(state: ResearchState) -> dict[str, Any]:
    return {}


def route_retrievers(state: ResearchState) -> list[str]:
    plan = _plan(state)
    if plan.query_type == "unanswerable" or not plan.strategies:
        return ["result_fusion"]
    mapping = {"vector": "vector_search", "keyword": "keyword_search", "graph": "graph_search",
               "measurement": "measurement_search"}
    return [mapping[s] for s in plan.strategies if s in mapping]


def _queries(state: ResearchState) -> list[str]:
    return [state["retrieval_query"], *(state.get("sub_questions") or [])]


def _merge(lists: list[list[tuple[str, float]]], k: int) -> list[tuple[str, float]]:
    """Interleave per-query rankings (keeps rank order)."""
    seen: dict[str, float] = {}
    order: list[str] = []
    for i in range(max((len(x) for x in lists), default=0)):
        for lst in lists:
            if i < len(lst) and lst[i][0] not in seen:
                seen[lst[i][0]] = lst[i][1]
                order.append(lst[i][0])
    return [(c, seen[c]) for c in order[:k]]


def vector_search(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    lists, trace = [], {}
    for q in _queries(state):
        res, trace = HR.vector_search(q, plan.retrieval_k)
        lists.append(res)
    return {"results": {"vector": _merge(lists, plan.retrieval_k)}, "traces": {"vector": trace},
            "timings": {"vector": _ms(t)}}


def keyword_search(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    lists, trace = [], {}
    for q in _queries(state):
        res, trace = HR.keyword_search(q, plan.retrieval_k)
        lists.append(res)
    return {"results": {"keyword": _merge(lists, plan.retrieval_k)}, "traces": {"keyword": trace},
            "timings": {"keyword": _ms(t)}}


def graph_search(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    res, trace, paths = HR.graph_search(state["retrieval_query"], plan, plan.retrieval_k)
    return {"results": {"graph": res}, "traces": {"graph": trace}, "graph_paths": paths, "timings": {"graph": _ms(t)}}


def measurement_search(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    res, trace, recs = HR.measurement_search(state["retrieval_query"], plan, plan.retrieval_k)
    return {"results": {"measurement": res}, "traces": {"measurement": trace}, "measurements": recs[:40],
            "timings": {"measurement": _ms(t)}}


def result_fusion(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    fused = HR.rrf_fuse(state.get("results") or {}, plan.weights, get_settings().RRF_K)
    return {"fused": [f.__dict__ for f in fused[: max(plan.retrieval_k * 2, 40)]], "timings": {"fusion": _ms(t)}}


def reranker(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    idx = HR.get_index()
    fused = [HR.Fused(**f) for f in state.get("fused") or []]
    n = min(len(fused), max(plan.top_k * 3, 24))
    opts = state.get("options") or {}
    if opts.get("no_rerank"):
        ranked, trace = [(f, None) for f in fused[:n]], {"skipped": "disabled by option"}
    else:
        ranked, trace = HR.rerank(state["retrieval_query"], fused, idx, n)
    return {"ranked": [{"fused": f.__dict__, "score": s} for f, s in ranked], "traces": {"rerank": trace},
            "timings": {"rerank": _ms(t)}}


def evidence_selector(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    idx = HR.get_index()
    ranked = [(HR.Fused(**r["fused"]), r["score"]) for r in state.get("ranked") or []]
    ev, trace = select_evidence(ranked, idx, plan, get_settings().MIN_RERANK_SCORE, state.get("graph_paths") or {})
    return {"evidence": [e.model_dump() for e in ev], "traces": {"selection": trace}, "timings": {"select": _ms(t)}}


def context_compressor(state: ResearchState) -> dict[str, Any]:
    from app.models.evidence import EvidenceChunk
    t = time.perf_counter()
    ev = [EvidenceChunk(**e) for e in state.get("evidence") or []]
    blocks, trace = compress(ev, state["question"], get_settings().MAX_CONTEXT_TOKENS)
    return {"context_blocks": blocks, "traces": {"compression": trace}, "timings": {"compress": _ms(t)}}


def _measurement_hints(state: ResearchState) -> str:
    blocks = state.get("context_blocks") or []
    by_chunk = {b["chunk_id"]: b["id"] for b in blocks}
    lines = []
    for m in state.get("measurements") or []:
        bid = by_chunk.get(m.get("chunk_id"))
        if not bid:
            continue
        cd = f" at {m['current_density']:g} {m['current_density_unit']}" if m.get("current_density") else ""
        lines.append(f"- [{bid}] {m.get('sample') or 'unattributed sample'}: {m['type']} {m['value']:g} {m['unit']}{cd}; "
                     f"electrolyte={m.get('electrolyte') or 'not stated'}; iR={m.get('ir_compensation') or 'not stated'}")
        if len(lines) >= 25:
            break
    if not lines:
        return ""
    return ("\nMachine-extracted measurement hints (verify against the block text; the block text wins):\n"
            + "\n".join(lines) + "\n")


def answer_generator(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    plan = _plan(state)
    blocks = state.get("context_blocks") or []
    it = (state.get("iterations") or 0) + 1
    if plan.query_type == "unanswerable":
        return {"status": "unanswerable", "iterations": it, "answer": {}, "timings": {"generate": _ms(t)}}
    if not blocks:
        return {"status": "no_evidence", "iterations": it, "answer": {}, "timings": {"generate": _ms(t)}}
    if (state.get("options") or {}).get("no_llm"):
        return {"status": "retrieval_only", "iterations": it, "answer": {}, "timings": {"generate": _ms(t)}}
    hist = state.get("history") or []
    hist_txt = ""
    if hist:
        last = hist[-4:]
        hist_txt = "Conversation so far (for reference resolution only; not evidence):\n" + "\n".join(
            f"{h['role']}: {h['content'][:300]}" for h in last)
    fb = state.get("feedback") or ""
    prompt = prompts.ANSWER_TEMPLATE.format(
        question=state["question"], history=hist_txt, qtype=plan.query_type, context=render_context(blocks),
        measurements=_measurement_hints(state),
        feedback=(f"\nYour previous answer failed validation:\n{fb}\nFix it: remove or correct unsupported claims; "
                  "only use numbers present in the cited blocks.\n") if fb else "")
    try:
        ans, usage = get_gemini().generate_json(prompt, AnswerSchema, purpose="answer", system=prompts.SYSTEM)
    except GeminiError as exc:
        return {"status": "llm_error", "iterations": it, "answer": {},
                "errors": [exc.user_message, str(exc)[:300]], "timings": {"generate": _ms(t)}}
    prev = (state.get("tokens") or {}).get("answer", 0)
    return {"answer": ans.model_dump(), "status": "generated", "iterations": it,
            "tokens": {"answer": prev + usage.total_tokens, "answer_prompt": usage.prompt_tokens},
            "timings": {"generate": _ms(t)}}


def citation_validator(state: ResearchState) -> dict[str, Any]:
    t = time.perf_counter()
    if state.get("status") != "generated":
        return {"validation": {"verdict": "not_run"}, "timings": {"validate": _ms(t)}}
    idx = HR.get_index()
    blocks = state.get("context_blocks") or []
    full = {b["id"]: idx.chunks[b["chunk_id"]].text if b["chunk_id"] in idx.chunks else b["text"] for b in blocks}
    v = validate_answer(state["answer"], blocks, full)
    fb = "\n".join(v["issues"][:12]) if v["verdict"] in ("failed", "partially_verified") else ""
    return {"validation": v, "feedback": fb, "timings": {"validate": _ms(t)}}


def after_validation(state: ResearchState) -> str:
    v = state.get("validation") or {}
    if state.get("status") != "generated":
        return "explain_limitation"
    verdict = v.get("verdict")
    if verdict == "verified":
        return "finalize"
    if verdict in ("failed", "partially_verified") and (state.get("iterations") or 0) < get_settings().MAX_AGENT_ITERATIONS:
        return "answer_generator"
    if verdict == "partially_verified":
        return "finalize"
    return "explain_limitation"


def finalize(state: ResearchState) -> dict[str, Any]:
    v = state.get("validation") or {}
    return {"status": "verified" if v.get("verdict") == "verified" else "partially_verified"}


def explain_limitation(state: ResearchState) -> dict[str, Any]:
    st = state.get("status")
    if st == "llm_error":
        return {"status": "llm_error"}
    if st == "retrieval_only":
        return {"status": "retrieval_only"}
    return {"status": "insufficient_evidence"}
