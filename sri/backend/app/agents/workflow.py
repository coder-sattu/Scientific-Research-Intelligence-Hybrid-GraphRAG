"""Typed LangGraph research workflow.

START → query_analyzer → query_planner → retrieval_router
      → {vector_search | keyword_search | graph_search | measurement_search} (parallel, plan-selected)
      → result_fusion → reranker → evidence_selector → context_compressor
      → answer_generator → citation_validator
      → finalize | answer_generator (bounded retry) | explain_limitation → END
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.agents import nodes as N
from app.agents.state import ResearchState


@lru_cache
def build_workflow():
    g = StateGraph(ResearchState)
    g.add_node("query_analyzer", N.query_analyzer)
    g.add_node("query_planner", N.query_planner)
    g.add_node("retrieval_router", N.retrieval_router)
    g.add_node("vector_search", N.vector_search)
    g.add_node("keyword_search", N.keyword_search)
    g.add_node("graph_search", N.graph_search)
    g.add_node("measurement_search", N.measurement_search)
    g.add_node("result_fusion", N.result_fusion)
    g.add_node("reranker", N.reranker)
    g.add_node("evidence_selector", N.evidence_selector)
    g.add_node("context_compressor", N.context_compressor)
    g.add_node("answer_generator", N.answer_generator)
    g.add_node("citation_validator", N.citation_validator)
    g.add_node("finalize", N.finalize)
    g.add_node("explain_limitation", N.explain_limitation)

    g.add_edge(START, "query_analyzer")
    g.add_edge("query_analyzer", "query_planner")
    g.add_edge("query_planner", "retrieval_router")
    g.add_conditional_edges("retrieval_router", N.route_retrievers,
                            ["vector_search", "keyword_search", "graph_search", "measurement_search", "result_fusion"])
    for n in ("vector_search", "keyword_search", "graph_search", "measurement_search"):
        g.add_edge(n, "result_fusion")
    g.add_edge("result_fusion", "reranker")
    g.add_edge("reranker", "evidence_selector")
    g.add_edge("evidence_selector", "context_compressor")
    g.add_edge("context_compressor", "answer_generator")
    g.add_edge("answer_generator", "citation_validator")
    g.add_conditional_edges("citation_validator", N.after_validation,
                            ["finalize", "answer_generator", "explain_limitation"])
    g.add_edge("finalize", END)
    g.add_edge("explain_limitation", END)
    return g.compile()


NODE_ORDER = ["query_analyzer", "query_planner", "retrieval_router", "vector_search", "keyword_search",
              "graph_search", "measurement_search", "result_fusion", "reranker", "evidence_selector",
              "context_compressor", "answer_generator", "citation_validator", "finalize", "explain_limitation"]
