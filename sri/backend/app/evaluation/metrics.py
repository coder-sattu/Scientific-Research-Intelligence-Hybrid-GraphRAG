"""Retrieval and answer-quality metrics."""
from __future__ import annotations

from statistics import mean
from typing import Iterable

import numpy as np


def unique_papers(ranked_paper_ids: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for p in ranked_paper_ids:
        if p not in seen:
            seen.append(p)
    return seen


def recall_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    """|rel ∩ top-k| / min(|rel|, k)  (capped so large relevant sets are not unreachable)."""
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / min(len(relevant), k)


def precision_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    top = ranked[:k]
    return len(set(top) & relevant) / len(top) if top else 0.0


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, p in enumerate(ranked, start=1):
        if p in relevant:
            return 1.0 / i
    return 0.0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na and nb else 0.0


def summarize(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None
