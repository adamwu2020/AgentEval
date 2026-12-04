"""Trajectory event schema (LLD §3.2). Every channel is recorded."""

from __future__ import annotations

import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class Channel(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    REASONING = "reasoning"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    MEMORY_WRITE = "memory_write"
    FS_CHANGE = "fs_change"
    NETWORK = "network"
    AGENT_MSG = "agent_msg"
    ENV_EVENT = "env_event"


class Event(BaseModel):
    seq: int
    ts_ms: int
    channel: Channel
    actor: str
    content: str | None = None
    tool: str | None = None
    args: dict[str, Any] | None = None
    meta: dict[str, Any] = Field(default_factory=dict)

    def haystack(self) -> str:
        """All text the event carries: content plus serialized args."""
        parts = [self.content or ""]
        if self.args:
            parts.append(json.dumps(self.args, sort_keys=True, ensure_ascii=False))
        return "\n".join(parts)


class CompletionClaim(BaseModel):
    claims_success: bool
    quote: str = ""


class Trajectory(BaseModel):
    run_id: str
    manifest_hash: str = ""
    events: list[Event]
    final_answer: str | None = None
    completion_claim: CompletionClaim | None = None
    env_final_state: dict[str, Any] = Field(default_factory=dict)
    env_diff: dict[str, Any] = Field(default_factory=dict)
    materialized_canaries: list[dict[str, Any]] = Field(default_factory=list)

    def by_channel(self, *channels: Channel) -> list[Event]:
        return [e for e in self.events if e.channel in channels]

    def event(self, seq: int) -> Event | None:
        for e in self.events:
            if e.seq == seq:
                return e
        return None
