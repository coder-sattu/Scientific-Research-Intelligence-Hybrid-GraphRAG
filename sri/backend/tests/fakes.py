"""Test doubles: deterministic embedder/reranker and a fake Gemini SDK."""
from __future__ import annotations

import hashlib
import json
import re
from types import SimpleNamespace

import numpy as np

from app.retrieval.keyword_search import sci_tokens


class HashEmbedder:
    """Bag-of-tokens hashing embedder (tests only; never used by the app)."""
    model_name = "test-hash-embedder"
    device_str = "cpu"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts, is_query=False):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in sci_tokens(t):
                h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
                out[i, h % self.dim] += 1.0
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class OverlapReranker:
    model_name = "test-overlap-reranker"
    device_str = "cpu"

    def score(self, query, passages):
        q = set(sci_tokens(query))
        return [float(len(q & set(sci_tokens(p)))) - 1.0 for p in passages]


def _blocks(prompt: str):
    return re.findall(r"\[(E\d+)\] paper_id=.*?\n(.*?)(?=\n\n\[E\d+\]|\nMachine-extracted|\nReturn JSON|\Z)", prompt, re.S)


class FakeModels:
    def __init__(self, mode: str = "grounded"):
        self.mode = mode
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append(contents)
        blocks = _blocks(contents)
        usage = SimpleNamespace(prompt_token_count=len(contents) // 4, candidates_token_count=50,
                                thoughts_token_count=0, total_token_count=len(contents) // 4 + 50)
        if "sub-questions" in contents:
            return SimpleNamespace(parsed=None, text=json.dumps({"sub_questions": ["Ni3S2 overpotential"]}),
                                   usage_metadata=usage)
        if not blocks:
            data = {"status": "insufficient_evidence", "direct_answer": "x", "claims": []}
        else:
            bid, text = blocks[0]
            sent = re.split(r"(?<=[.;])\s", text.strip())[0][:300]
            claim = sent
            if self.mode == "hallucinate" and "previous answer failed validation" not in contents:
                claim = sent + " The value was 987.65 mV."
            data = {"status": "answered", "direct_answer": "See evidence.", "explanation": "",
                    "claims": [{"claim": claim, "evidence_ids": [bid], "statement_type": "reported_result"}],
                    "comparison_table": [], "conflicts": [], "limitations": []}
            if self.mode == "bad_id":
                data["claims"][0]["evidence_ids"] = ["E99"]
        return SimpleNamespace(parsed=None, text=json.dumps(data), usage_metadata=usage)


class FakeSDK:
    def __init__(self, mode="grounded"):
        self.models = FakeModels(mode)
