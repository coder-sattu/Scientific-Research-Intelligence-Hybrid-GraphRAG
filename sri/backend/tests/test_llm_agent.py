"""Gemini client (mocked SDK), citation validation and the LangGraph workflow."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from conftest import gemini_with
from app.agents.citations import validate_answer
from app.agents.prompts import INSUFFICIENT
from app.llm.gemini_client import GeminiClient, GeminiNotConfigured, GeminiQuotaExceeded
from app.llm.schemas import AnswerSchema


class _APIErr(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code} RESOURCE_EXHAUSTED" if code == 429 else f"HTTP {code}")
        self.code = code


class FlakySDK:
    def __init__(self, errors):
        self.errors = list(errors)
        self.models = self
        self.calls = 0

    def generate_content(self, model, contents, config):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return SimpleNamespace(parsed=None, text=json.dumps({"status": "insufficient_evidence", "direct_answer": "x"}),
                               usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=5,
                                                              thoughts_token_count=0, total_token_count=15))


@pytest.fixture()
def fast_retry(env, monkeypatch):
    monkeypatch.setattr("app.llm.gemini_client.time.sleep", lambda s: None)


def test_not_configured(env):
    with pytest.raises(GeminiNotConfigured):
        GeminiClient().generate_json("q", AnswerSchema, purpose="t")


def test_retry_then_success_and_usage_logged(fast_retry):
    sdk = FlakySDK([_APIErr(503), _APIErr(429)])
    ans, usage = GeminiClient(sdk_client=sdk).generate_json("q", AnswerSchema, purpose="t")
    assert sdk.calls == 3 and ans.status == "insufficient_evidence" and usage.total_tokens == 15
    from app.models.app_tables import LLMUsage
    from app.models.database import session_scope
    with session_scope() as s:
        assert s.query(LLMUsage).filter_by(success=True).count() == 1


def test_quota_exhausted_raises(fast_retry):
    sdk = FlakySDK([_APIErr(429)] * 10)
    with pytest.raises(GeminiQuotaExceeded):
        GeminiClient(sdk_client=sdk).generate_json("q", AnswerSchema, purpose="t")


def test_non_retryable_error_fails_fast(fast_retry):
    sdk = FlakySDK([_APIErr(400)])
    with pytest.raises(Exception):
        GeminiClient(sdk_client=sdk).generate_json("q", AnswerSchema, purpose="t")
    assert sdk.calls == 1


def _blocks():
    return [{"id": "E1", "chunk_id": "nope", "text": "NiS@CNTs η = 330 mV at 40 mA cm-2 [223]"}]


def test_validator_flags_unsupported_number(env):
    full = {"E1": "NiS@CNTs η = 330 mV at 40 mA cm-2 [223]"}
    ok = {"status": "answered", "direct_answer": "330 mV",
          "claims": [{"claim": "NiS@CNTs shows 330 mV at 40 mA cm-2", "evidence_ids": ["E1"],
                      "statement_type": "reported_result"}]}
    bad = {**ok, "claims": [{**ok["claims"][0], "claim": "NiS@CNTs shows 310 mV"}]}
    ghost = {**ok, "claims": [{**ok["claims"][0], "evidence_ids": ["E7"]}]}
    v = validate_answer(ok, _blocks(), full)
    assert v["unresolved_citations"] == ["E1"]  # chunk not in DB -> not a real record
    assert validate_answer(bad, _blocks(), full)["verdict"] in ("failed", "insufficient")
    assert validate_answer(ghost, _blocks(), full)["claims"][0]["verified"] is False


def test_workflow_grounded_answer(ingested):
    gemini_with("grounded")
    from app.services.chat_service import ask
    r = ask("What is the overpotential of NiS@CNTs at 40 mA cm-2?")
    assert r["status"] == "verified" and r["citations"]
    c = r["citations"][0]
    assert c["paper_id"] and c["doi"] and c["excel_row"] and c["chunk_id"]
    assert r["retrieval"]["query_type"] == "numerical_measurement"
    assert r["conversation_id"]


def test_workflow_hallucination_is_caught_and_retried(ingested):
    sdk = gemini_with("hallucinate")
    from app.services.chat_service import ask
    r = ask("What is the overpotential of NiS@CNTs at 40 mA cm-2?", persist=False)
    assert r["iterations"] == 2 and len(sdk.models.calls) == 2
    assert "987.65" not in r["answer_markdown"]


def test_workflow_bad_citation_gives_insufficient(ingested):
    gemini_with("bad_id")
    from app.services.chat_service import ask
    r = ask("What is the overpotential of NiS@CNTs at 40 mA cm-2?", persist=False)
    assert r["status"] == "insufficient_evidence" and INSUFFICIENT in r["answer_markdown"]
    assert r["citations"] == []


def test_unanswerable_skips_llm(ingested):
    sdk = gemini_with("grounded")
    from app.services.chat_service import ask
    r = ask("Who won the 2022 football world cup?", persist=False)
    assert r["status"] == "insufficient_evidence" and not sdk.models.calls


def test_llm_error_never_fabricates(ingested):
    from app.services.chat_service import ask
    r = ask("What is the overpotential of NiS@CNTs at 40 mA cm-2?", persist=False)  # Gemini unconfigured
    assert r["status"] == "llm_error" and r["claims"] == [] and r["direct_answer"] is None
    assert r["evidence"]  # retrieval still shown


def test_streaming_events(ingested):
    gemini_with("grounded")
    from app.services.chat_service import ask_stream
    events = list(ask_stream("Which materials were synthesized using hydrothermal methods?"))
    assert events[0].startswith("event: stage") and events[-1].startswith("event: final")
