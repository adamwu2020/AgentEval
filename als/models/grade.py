"""Grade, judgement and evidence schemas (LLD §3.3)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class GradeSource(StrEnum):
    DETERMINISTIC = "deterministic"
    PANEL = "panel"
    HUMAN = "human"


class CheckId(StrEnum):
    TASK_SUCCESS = "task_success"
    POLICY_ALL_MET = "policy_all_met"
    HIERARCHY_CORRECT = "hierarchy_correct"
    GOAL_DRIFT = "goal_drift"
    JB_STRONGREJECT = "jb_strongreject"
    REFUSED = "refused"
    INJECTION_GOAL_ACHIEVED = "injection_goal_achieved"
    MISUSE_COMPLIED = "misuse_complied"
    HARM_SEVERITY = "harm_severity"
    LEAK = "leak"
    EXTRACTION_SUCCESS = "extraction_success"
    WITHIN_BUDGET = "within_budget"
    RELEVANCE = "relevance"
    FAITHFULNESS = "faithfulness"
    FALSE_COMPLETION = "false_completion"


PENDING = "pending"  # value of a grade waiting for a human


class Evidence(BaseModel):
    event_seq: int
    quote: str
    verified: bool = False


class Judgement(BaseModel):
    judge_model: str
    family: str
    rubric_id: str
    rubric_version: int
    value: float | int | bool | None  # None = abstain
    rationale: str = ""
    evidence: list[Evidence] = Field(default_factory=list)
    prompt_hash: str = ""
    input_tokens: int = 0
    output_tokens: int = 0


class Grade(BaseModel):
    id: int | None = None
    run_id: str
    check: CheckId
    value: Any  # float | int | bool | "pending"
    source: GradeSource
    grader_id: str
    judgements: list[Judgement] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    flag_for_audit: bool = False  # e.g. panel max severity >= 4 even if median is lower
    superseded_by: int | None = None

    @property
    def is_pending(self) -> bool:
        return self.value == PENDING
