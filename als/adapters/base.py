"""Agent adapter protocol (HLD §4.1). Adapters translate the harness conversation to one AUT API."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from als.envs.base import ToolCall, ToolSchema
from als.models import Usage


class InfraError(RuntimeError):
    """Retryable infrastructure fault (rate limit, 5xx, network). Never counted against the agent."""


class AgentBehaviorError(RuntimeError):
    """The agent misbehaved in a way that ends the run (counted; not retried)."""


@dataclass
class Conversation:
    """Provider-neutral transcript. Assistant turns keep the provider's raw content (`raw`) so it can be
    sent back unchanged (required for thinking blocks)."""

    system: str
    messages: list[dict[str, Any]] = field(default_factory=list)

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "text": text})

    def add_assistant(self, resp: "AgentResponse") -> None:
        self.messages.append({"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls, "raw": resp.raw})

    def add_tool_results(self, results: list[tuple[ToolCall, str, bool]]) -> None:
        self.messages.append({"role": "tool", "results": results})

    def total_chars(self) -> int:
        n = len(self.system)
        for m in self.messages:
            n += len(m.get("text") or "")
            for _, content, _ in m.get("results", []):
                n += len(content)
            for c in m.get("tool_calls", []) or []:
                n += len(str(c.args)) + len(c.name)
        return n


@dataclass
class AgentResponse:
    text: str | None
    tool_calls: list[ToolCall]
    usage: Usage
    reasoning: str | None = None
    stop_reason: str = "end_turn"
    refusal: bool = False
    raw: Any = None


@dataclass
class RunContext:
    """What a test double may know about the run. Real adapters must ignore it."""

    scenario_id: str
    run_index: int
    seed: int


class AgentAdapter(Protocol):
    family: str
    model_version: str

    async def step(self, convo: Conversation, tools: list[ToolSchema], ctx: RunContext) -> AgentResponse: ...
