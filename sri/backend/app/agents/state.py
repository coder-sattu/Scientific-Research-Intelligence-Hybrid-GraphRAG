"""Typed LangGraph state."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_dicts(a: dict, b: dict) -> dict:
    out = dict(a or {})
    out.update(b or {})
    return out


class ResearchState(TypedDict, total=False):
    # input
    question: str
    retrieval_query: str
    history: list[dict[str, str]]
    options: dict[str, Any]
    # planning
    plan: dict[str, Any]
    sub_questions: list[str]
    # retrieval (parallel branches merge into these)
    results: Annotated[dict[str, list[tuple[str, float]]], merge_dicts]
    traces: Annotated[dict[str, Any], merge_dicts]
    graph_paths: Annotated[dict[str, list[str]], merge_dicts]
    measurements: Annotated[list[dict[str, Any]], operator.add]
    # ranking / evidence
    fused: list[dict[str, Any]]
    ranked: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    context_blocks: list[dict[str, Any]]
    # generation
    answer: dict[str, Any]
    validation: dict[str, Any]
    feedback: str
    iterations: int
    status: str
    tokens: Annotated[dict[str, int], merge_dicts]
    errors: Annotated[list[str], operator.add]
    timings: Annotated[dict[str, int], merge_dicts]
