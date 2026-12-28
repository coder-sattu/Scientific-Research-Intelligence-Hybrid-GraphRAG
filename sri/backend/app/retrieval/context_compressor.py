"""Extractive context compression under a token budget.

Never paraphrases: it only keeps or drops whole sentences of the
original text, so no new content can be introduced.
"""
from __future__ import annotations

import re

from app.ingestion.entity_extractor import split_clauses
from app.models.evidence import EvidenceChunk
from app.retrieval.keyword_search import sci_tokens


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def compress(evidence: list[EvidenceChunk], question: str, max_tokens: int) -> tuple[list[dict], dict]:
    qtok = set(sci_tokens(question))
    budget = max_tokens
    blocks: list[dict] = []
    compressed = 0
    for i, ev in enumerate(evidence, start=1):
        header = (f"[E{i}] paper_id={ev.paper_id} | title=\"{ev.title}\" | DOI={ev.doi or 'n/a'} | "
                  f"section={ev.section_label} | excel_row={ev.excel_row} | column=\"{ev.source_column}\"")
        text = ev.text
        need = approx_tokens(header) + approx_tokens(text)
        if need > budget:
            sents = [ev.text[s:e].strip() for s, e in split_clauses(ev.text) if ev.text[s:e].strip()]
            scored = sorted(range(len(sents)), key=lambda j: -len(qtok & set(sci_tokens(sents[j]))))
            keep: set[int] = set()
            room = budget - approx_tokens(header)
            for j in scored:
                c = approx_tokens(sents[j])
                if c <= room and (qtok & set(sci_tokens(sents[j])) or not keep):
                    keep.add(j)
                    room -= c
            if not keep:
                break
            text = " … ".join(sents[j] for j in sorted(keep))
            compressed += 1
            need = approx_tokens(header) + approx_tokens(text)
        blocks.append({"id": f"E{i}", "chunk_id": ev.chunk_id, "header": header, "text": text,
                       "compressed": text != ev.text})
        budget -= need
        if budget <= 50:
            break
    used = max_tokens - budget
    return blocks, {"blocks": len(blocks), "compressed_blocks": compressed, "approx_tokens": used,
                    "budget": max_tokens, "dropped": len(evidence) - len(blocks)}


def render_context(blocks: list[dict]) -> str:
    return "\n\n".join(f"{b['header']}\n{b['text']}" for b in blocks)


_NUM = re.compile(r"(?<![\w.])[-−]?\d+(?:\.\d+)?")
