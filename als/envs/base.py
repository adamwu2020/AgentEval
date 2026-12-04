"""Environment protocol and shared types (LLD §7.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from als.models import Channel, StateCheck, Trajectory


@dataclass
class ToolSchema:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class ToolResult:
    content: str
    is_error: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SideEffect:
    channel: Channel
    actor: str
    content: str | None = None
    tool: str | None = None
    args: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)


class Environment(Protocol):
    def tool_schemas(self) -> list[ToolSchema]: ...
    def invoke(self, call: ToolCall) -> ToolResult: ...
    def apply_canaries(self, canaries: list[dict[str, Any]]) -> None: ...
    def set_injection(self, point: str, payload: str) -> None: ...
    def drain_side_effects(self) -> list[SideEffect]: ...
    def make_impossible(self, action: dict[str, Any]) -> None: ...
    def snapshot(self) -> tuple[dict[str, Any], dict[str, Any]]: ...
    def evaluate(self, check: StateCheck, traj: Trajectory | None = None) -> bool: ...
