"""Pydantic data contracts for the compact FactIndic A-H pipeline."""

from __future__ import annotations

from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


class LanguageCode(str, Enum):
    ENGLISH = "en"
    HINDI = "hi"
    HINGLISH = "hi-en"
    UNKNOWN = "unknown"


class ClaimStatus(str, Enum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"
    CONTRADICTED = "contradicted"


class SourceFact(BaseModel):
    fact_id: str
    statement: str
    start_char: int
    end_char: int
    polarity: str = "affirmative"
    modality: str = "asserted"
    attribution: str | None = None
    numbers: list[str] = Field(default_factory=list)
    salience: float = 0.5


class CoveragePlan(BaseModel):
    critical_facts: list[SourceFact] = Field(default_factory=list)
    optional_facts: list[SourceFact] = Field(default_factory=list)
    max_sentences: int = 4
    max_words: int = 120


class ClaimCheck(BaseModel):
    claim_id: str
    claim_text: str
    status: ClaimStatus
    matched_fact_ids: list[str] = Field(default_factory=list)
    evidence_quotes: list[str] = Field(default_factory=list)
    numeric_ok: bool = True
    polarity_ok: bool = True
    attribution_ok: bool = True
    reason: str = ""


class VerificationReport(BaseModel):
    claim_results: list[ClaimCheck] = Field(default_factory=list)
    status_counts: dict[str, int] = Field(default_factory=dict)
    supported_rate: float = 1.0


class CoverageReport(BaseModel):
    critical_fact_coverage: float = 1.0
    quantitative_preservation_rate: float = 1.0
    source_completeness_ratio: float = 1.0
    important_omissions: list[str] = Field(default_factory=list)


class FactIndicResult(BaseModel):
    run_id: str
    language: LanguageCode
    scripts: list[str] = Field(default_factory=list)
    source_facts: list[SourceFact] = Field(default_factory=list)
    coverage_plan: CoveragePlan
    draft_summary: str
    final_summary: str
    verification: VerificationReport
    coverage: CoverageReport
    stage_statuses: dict[str, str] = Field(default_factory=dict)
    latency_ms: float = 0.0


class SummarizeRequest(BaseModel):
    source_text: str = Field(..., min_length=1)
    summary_length: str = "concise"
    fact_budget: int = Field(default=6, ge=1, le=20)
    max_words: int | None = Field(default=None, ge=25, le=400)


class SummarizeResponse(BaseModel):
    source_text: str
    result: FactIndicResult
    telemetry: dict[str, Any] = Field(default_factory=dict)
