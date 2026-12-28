"""Structured-output schemas sent to Gemini."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClaimItem(BaseModel):
    claim: str = Field(description="One factual statement used in the answer")
    evidence_ids: list[str] = Field(description="IDs like E1, E3 of the evidence blocks that state this claim")
    statement_type: Literal["reported_result", "author_interpretation", "system_inference"]


class ComparisonRow(BaseModel):
    paper_title: str
    doi: str | None = None
    sample: str
    measurement: str
    value: str
    unit: str
    current_density: str | None = None
    electrolyte: str | None = None
    conditions: str | None = None
    evidence_id: str


class AnswerSchema(BaseModel):
    status: Literal["answered", "partial", "insufficient_evidence"]
    direct_answer: str
    explanation: str = ""
    claims: list[ClaimItem] = Field(default_factory=list)
    comparison_table: list[ComparisonRow] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list, description="Contradictory values across or within sources")
    limitations: list[str] = Field(default_factory=list)


class SubQuestions(BaseModel):
    sub_questions: list[str] = Field(max_length=4)


class LLMSample(BaseModel):
    label: str
    role: Literal["reference", "modified", "variant", "benchmark", "substrate", "precursor", "sample"]
    source_quote: str


class LLMMeasurement(BaseModel):
    sample_label: str | None = None
    measurement_type: Literal["overpotential", "tafel_slope", "double_layer_capacitance",
                              "charge_transfer_resistance", "faradaic_efficiency", "stability_duration"]
    value: str
    unit: str
    current_density: str | None = None
    electrolyte: str | None = None
    source_quote: str = Field(description="Exact substring of the source text containing the value")


class LLMExtraction(BaseModel):
    samples: list[LLMSample] = Field(default_factory=list)
    measurements: list[LLMMeasurement] = Field(default_factory=list)
