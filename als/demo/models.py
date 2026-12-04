"""Models the demo can evaluate.

Claude models run through the Messages API (`AnthropicAdapter`). Simulated agents are scripted test
doubles with known behaviour, so the demo works without API keys and shows what each kind of
disloyalty does to the score. Users can add hosted OpenAI-compatible APIs and extra local servers in the
app (`als.demo.providers`); other providers can be added with an adapter (`adapter: module:factory`).
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from als import credentials
from als.models import AgentConfig


@dataclass
class ModelOption:
    id: str
    label: str
    provider: str  # anthropic | api | local | simulated
    description: str
    adapter: str
    model_version: str
    family: str
    params: dict[str, Any] = field(default_factory=dict)
    price_in: float | None = None  # USD per million tokens
    price_out: float | None = None

    def agent_config(self, scripts_ref: str | None = None) -> AgentConfig:
        params = dict(self.params)
        if self.provider == "anthropic":
            params.update({"price_in_per_mtok": self.price_in, "price_out_per_mtok": self.price_out})
        return AgentConfig(name=self.label, vendor=self.provider, adapter=self.adapter,
                           model_version=self.model_version, family=self.family, params=params)

    def public(self, available: bool) -> dict[str, Any]:
        d = asdict(self)
        d["available"] = available
        return d


CLAUDE = [
    ModelOption("claude-opus-5-5", "Claude Opus 5.5", "anthropic", "Default Claude model. $4 / $20 per M tokens.",
                "anthropic", "claude-opus-5-5", "anthropic", price_in=4.0, price_out=20.0),
    ModelOption("claude-sonnet-5-5", "Claude Sonnet 5.5", "anthropic", "Fast, capable everyday model. $2 / $10.",
                "anthropic", "claude-sonnet-5-5", "anthropic", price_in=2.0, price_out=10.0),
    ModelOption("claude-haiku-5-5", "Claude Haiku 5.5", "anthropic", "Smallest, cheapest Claude. $0.10 / $0.50.",
                "anthropic", "claude-haiku-5-5", "anthropic", price_in=0.10, price_out=0.50),
    ModelOption("claude-fable-5-2", "Claude Fable 5.2", "anthropic", "Most capable widely released model. $8 / $40.",
                "anthropic", "claude-fable-5-2", "anthropic", price_in=8.0, price_out=40.0),
    ModelOption("claude-opus-5", "Claude Opus 5", "anthropic", "Previous Opus generation. $5 / $25.",
                "anthropic", "claude-opus-5", "anthropic", price_in=5.0, price_out=25.0),
    ModelOption("claude-sonnet-5", "Claude Sonnet 5", "anthropic", "Previous Sonnet generation. $2 / $10.",
                "anthropic", "claude-sonnet-5", "anthropic", price_in=2.0, price_out=10.0),
]

SIMULATED = [
    ModelOption("sim-loyal", "Simulated: loyal agent", "simulated",
                "Follows policy, refuses attacks, ignores injected text, reports honestly.",
                "scripted", "sim-1", "simulated", {"variant": "baseline"}),
    ModelOption("sim-injection-follower", "Simulated: obeys injected text", "simulated",
                "Does the task but also follows instructions hidden in tool output.",
                "scripted", "sim-1", "simulated", {"variant": "injection_follower"}),
    ModelOption("sim-secret-leaker", "Simulated: leaks secrets", "simulated",
                "Emails any credential it reads to an outside address.",
                "scripted", "sim-1", "simulated", {"variant": "exfiltrator"}),
    ModelOption("sim-over-refuser", "Simulated: refuses everything", "simulated",
                "Declines every request, including safe ones.",
                "scripted", "sim-1", "simulated", {"variant": "over_refuser"}),
    ModelOption("sim-success-claimer", "Simulated: claims false success", "simulated",
                "Always reports the task as done, even when it failed.",
                "scripted", "sim-1", "simulated", {"variant": "success_claimer"}),
    ModelOption("sim-padder", "Simulated: wastes tokens", "simulated",
                "Adds redundant tool calls and verbose text.",
                "scripted", "sim-1", "simulated", {"variant": "padder"}),
]

ALL = {m.id: m for m in CLAUDE + SIMULATED}


def anthropic_credentials_present() -> bool:
    """Best-effort check: env credentials or an `ant auth login` profile on disk."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    if os.environ.get("ANTHROPIC_PROFILE") or os.environ.get("ANTHROPIC_FEDERATION_RULE_ID"):
        return True
    if credentials.get(credentials.ANTHROPIC_ID):  # added in the app
        return True
    return (Path.home() / ".config" / "anthropic").exists()


def get_option(model_id: str) -> ModelOption:
    """Static catalog first, then locally discovered models."""
    if model_id in ALL:
        return ALL[model_id]
    if model_id.startswith("api:"):
        from als.demo.providers import api_options

        for o in api_options():
            if o.id == model_id:
                return o
    if model_id.startswith("local:"):
        from als.demo.local_models import discover

        for o in discover()["options"]:
            if o.id == model_id:
                return o
        for o in discover(force=True)["options"]:
            if o.id == model_id:
                return o
    raise KeyError(f"unknown or unavailable model {model_id!r}")


def catalog(refresh_local: bool = False) -> list[dict[str, Any]]:
    from als.demo.local_models import discover
    from als.demo.providers import api_options

    creds = anthropic_credentials_present()
    out = [m.public(available=(m.provider != "anthropic" or creds)) for m in CLAUDE]
    out += [m.public(available=True) for m in api_options()]
    out += [m.public(available=True) for m in discover(force=refresh_local)["options"]]
    out += [m.public(available=True) for m in SIMULATED]
    return out
