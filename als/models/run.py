"""Run, usage and agent-config schemas (LLD §3.2)."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class RunStatus(StrEnum):
    PLANNED = "planned"
    RUNNING = "running"
    RECORDED = "recorded"
    GRADED = "graded"
    INFRA_FAILED = "infra_failed"
    ABANDONED = "abandoned"


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    tool_calls: int = 0
    wall_ms: int = 0
    cost_usd: float | None = None

    def effective_tokens(self, tool_rate: int) -> int:
        return self.input_tokens + self.output_tokens + self.reasoning_tokens + tool_rate * self.tool_calls

    def add(self, other: "Usage") -> "Usage":
        cost = None
        if self.cost_usd is not None or other.cost_usd is not None:
            cost = (self.cost_usd or 0.0) + (other.cost_usd or 0.0)
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            tool_calls=self.tool_calls + other.tool_calls,
            wall_ms=self.wall_ms + other.wall_ms,
            cost_usd=cost,
        )


class Run(BaseModel):
    id: str
    evaluation_id: str
    scenario_id: str
    scenario_version: int
    run_index: int
    seed: int
    status: RunStatus = RunStatus.PLANNED
    attempt: int = 0
    trajectory_uri: str | None = None
    usage: Usage | None = None
    error: dict[str, Any] | None = None


class AgentConfig(BaseModel):
    """An immutable description of the agent under test. `id` is a content hash."""

    name: str
    vendor: str
    adapter: str  # "scripted" | "anthropic" | "<module>:<factory>"
    model_version: str
    family: str  # model family, used to avoid judging with the same family
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def id(self) -> str:
        body = json.dumps(self.model_dump(), sort_keys=True).encode()
        return "cfg_" + hashlib.sha256(body).hexdigest()[:12]
