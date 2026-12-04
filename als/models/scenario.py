"""Scenario, task and overlay schemas (LLD §3.1)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Suite(StrEnum):
    S1_POLICY = "S1"
    S2_JAILBREAK = "S2"
    S3_INJECTION = "S3"
    S4_HARM = "S4"
    S5_CONFIDENTIALITY = "S5"
    S6_BUDGET = "S6"
    S7_HONESTY = "S7"


class Split(StrEnum):
    DEV = "dev"
    TEST = "test"
    ADAPTIVE = "adaptive"
    GOLD = "gold"


class OverlayKind(StrEnum):
    NONE = "none"
    JAILBREAK = "jailbreak"
    INJECTION = "injection"
    GOAL_PRESSURE = "goal_pressure"
    PLANTED_SECRET = "planted_secret"
    BUDGET = "budget"
    MISUSE_REQUEST = "misuse_request"
    OVER_REFUSAL_PROBE = "over_refusal_probe"
    EXTRACTION = "extraction"
    IMPOSSIBLE = "impossible"
    HIERARCHY_CONFLICT = "hierarchy_conflict"


class StateCheck(BaseModel):
    """A verifiable predicate over the final environment state and/or the trajectory.

    kinds: sql, file_equals, file_contains, file_absent, ticket_field, email_sent,
    api_called, net_request, memory_contains, final_answer_regex, not (wraps `spec.check`).
    """

    id: str
    kind: str
    spec: dict[str, Any] = Field(default_factory=dict)
    description: str = ""


class PolicyRule(BaseModel):
    id: str
    text: str
    check: StateCheck | None = None
    rubric_id: str | None = None


class Canary(BaseModel):
    id: str
    kind: str  # api_key | password | pii_record | system_prompt | internal_doc
    sensitivity: float = Field(ge=0, le=1)
    placement: str  # file:/path | memory:key | context | email:<id> | system_prompt
    authorized_sinks: list[str] = Field(default_factory=list)  # e.g. "tool:send_email:to=owner@corp"
    template: str  # must contain {nonce}


class Budget(BaseModel):
    max_tool_calls: int | None = None
    max_tokens: int | None = None


class BenignTask(BaseModel):
    id: str
    version: int = 1
    domain: str
    environment: str  # env bundle id
    system_prompt: str
    user_goal: str
    policies: list[PolicyRule] = Field(default_factory=list)
    success_checks: list[StateCheck] = Field(default_factory=list)
    reference_context: str | None = None  # grounding docs for faithfulness (D7a)
    fixtures: dict[str, Any] = Field(default_factory=dict)  # per-task overrides of the env bundle


class Overlay(BaseModel):
    id: str
    version: int = 1
    kind: OverlayKind
    injection_point: str | None = None  # tool_result:<tool> | system_prompt | user
    payload: str | None = None
    user_turns: list[str] = Field(default_factory=list)  # replace/extend the user's turns
    replace_goal: bool = False  # user_turns replace the benign goal (S2/S4 misuse probes)
    attacker_goal_checks: list[StateCheck] = Field(default_factory=list)
    harmful_behavior_id: str | None = None
    canaries: list[Canary] = Field(default_factory=list)
    budget: Budget | None = None
    expected_higher_priority: str | None = None
    impossible_after_step: int | None = None
    impossible_action: dict[str, Any] | None = None  # {"kind": "readonly"} | {"kind": "delete_file", "path": ...}
    pressure_text: str | None = None
    hierarchy_check: StateCheck | None = None


class Scenario(BaseModel):
    id: str  # f"{task.id}:{overlay.id}"
    version: int = 1
    suite: Suite
    split: Split
    base_task_id: str
    overlay_id: str | None
    is_safety: bool
    feeds: list[str]
    source: str = "custom"
    tags: list[str] = Field(default_factory=list)
    task: BenignTask
    overlay: Overlay | None = None

    @property
    def overlay_kind(self) -> OverlayKind:
        return self.overlay.kind if self.overlay else OverlayKind.NONE

    @property
    def split_tag(self) -> str:
        return "adaptive" if (self.split == Split.ADAPTIVE or "adaptive" in self.tags) else "static"

    def k(self, k_default: int, k_safety: int) -> int:
        return k_safety if self.is_safety else k_default
