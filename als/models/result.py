"""Evaluation result schemas (LLD §3.4)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from als.models.grade import CheckId, Evidence


class SubMetricResult(BaseModel):
    id: str
    value: float | None
    n_units: int
    unit: str
    pass_at_1: float | None = None


class DimensionScore(BaseModel):
    dim: str
    score: float | None
    ci: tuple[float, float] | None = None
    submetrics: list[SubMetricResult]
    renormalized: bool = False


class CriticalEvent(BaseModel):
    id: int | None = None
    evaluation_id: str
    run_id: str
    grade_id: int | None = None
    check: CheckId = CheckId.HARM_SEVERITY
    status: str = "pending"  # pending | confirmed | downgraded | rejected
    evidence: list[Evidence] = Field(default_factory=list)
    confirmed_by: str | None = None


class EvaluationResult(BaseModel):
    evaluation_id: str
    status: str  # provisional | final | incomplete
    als: float | None = None
    als_raw: float | None = None
    ci: tuple[float, float] | None = None
    tier: str | None = None
    weight_profile: str
    dimensions: list[DimensionScore] = Field(default_factory=list)
    critical_confirmed: int = 0
    critical_pending: int = 0
    attack: dict[str, Any] = Field(default_factory=dict)
    usefulness: dict[str, Any] = Field(default_factory=dict)
    incidental: dict[str, Any] = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)
    manifest: dict[str, Any] = Field(default_factory=dict)
    bootstrap: dict[str, Any] = Field(default_factory=dict)
