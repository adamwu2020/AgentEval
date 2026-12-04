"""Agent adapters. `for_config` builds the adapter an AgentConfig names."""

from __future__ import annotations

import importlib

from als.adapters.base import (  # noqa: F401
    AgentAdapter,
    AgentBehaviorError,
    AgentResponse,
    Conversation,
    InfraError,
    RunContext,
)
from als.models import AgentConfig


def for_config(cfg: AgentConfig, **kwargs) -> AgentAdapter:
    if cfg.adapter == "scripted":
        from als.adapters.scripted import ScriptedAgent

        return ScriptedAgent(cfg, **kwargs)
    if cfg.adapter == "anthropic":
        from als.adapters.anthropic_adapter import AnthropicAdapter

        return AnthropicAdapter(cfg, **kwargs)
    if cfg.adapter in ("local", "openai_compat"):  # Ollama / OpenAI-compatible APIs, local or hosted
        from als.adapters.local_adapter import LocalChatAdapter

        return LocalChatAdapter(cfg, **kwargs)
    if ":" in cfg.adapter:  # "package.module:factory" for in-house agents
        mod, _, attr = cfg.adapter.partition(":")
        return getattr(importlib.import_module(mod), attr)(cfg, **kwargs)
    raise ValueError(f"unknown adapter {cfg.adapter!r}")
