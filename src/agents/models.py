"""Typed data contracts for the investigation system (structured output between agents)."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

_UNSAFE = re.compile(r"[^A-Za-z0-9 _\-]")


def mask_id(value: str) -> str:
    """'CUST00042' -> 'CU***42'. Identifiers are masked in reports and in any text sent to an LLM."""
    value = str(value)
    return "***" if len(value) <= 4 else f"{value[:2]}***{value[-2:]}"


def sanitize_text(value, max_len: int = 40) -> str:
    """Free-text fields (city, category) are untrusted input. Keep only harmless characters so they cannot
    smuggle instructions into a prompt."""
    return _UNSAFE.sub("", str(value))[:max_len].strip() or "UNKNOWN"


class Evidence(BaseModel):
    id: str
    kind: Literal["model", "transaction", "behaviour", "history", "counter"]
    statement: str
    source: str
    values: dict[str, float | int | str | bool] = Field(default_factory=dict)


class ToolCallLog(BaseModel):
    name: str
    args: dict
    ok: bool
    error: str | None = None


class AgentLogEntry(BaseModel):
    agent: str
    started_at: datetime
    duration_ms: float
    tool_calls: list[ToolCallLog] = Field(default_factory=list)
    summary: str
    warnings: list[str] = Field(default_factory=list)


class RiskAnalysis(BaseModel):
    model_probability: float
    anomaly_percentile: float
    risk_score: float
    risk_category: Literal["Low", "Medium", "High", "Critical"]
    confidence: str
    signal_agreement: str
    concern_evidence_ids: list[str]
    counter_evidence_ids: list[str]
    data_quality_flags: list[str]


class PolicyReference(BaseModel):
    id: str
    title: str
    score: float


class Recommendation(BaseModel):
    engine_action: str
    recommended_action: str
    next_steps: list[str]
    policy_references: list[PolicyReference]
    requires_human_approval: Literal[True] = True


class ReviewDecision(BaseModel):
    decision: Literal["approve_recommendation", "reject_recommendation", "escalate", "mark_false_positive"]
    reviewer: str = Field(min_length=2, max_length=64)
    notes: str = Field(min_length=5, max_length=2000)
    confirmed_fraud: bool | None = None            # the analyst's label, used later for retraining

    @model_validator(mode="after")
    def _label_consistency(self):
        if self.decision == "mark_false_positive":
            if self.confirmed_fraud is True:
                raise ValueError("a false positive cannot also be confirmed fraud")
            self.confirmed_fraud = False
        return self


class ReviewRecord(ReviewDecision):
    reviewed_at: datetime


class InvestigationReport(BaseModel):
    investigation_id: str
    transaction_id: str
    created_at: datetime
    status: Literal["pending_human_review", "reviewed"] = "pending_human_review"
    summary: str
    model_assessment: dict                         # exact copy of the stored model output; agents never alter it
    evidence: list[Evidence]
    explanation: str
    explanation_source: Literal["template", "llm"]
    guardrail_notes: list[str]
    analysis: RiskAnalysis
    recommendation: Recommendation
    limitations: list[str]
    agent_log: list[AgentLogEntry]
    generated_by: str
    review: ReviewRecord | None = None
