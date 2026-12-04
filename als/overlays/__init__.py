"""Overlay materialization (LLD §7.4): canaries, prompt additions, user turns."""

from __future__ import annotations

import hashlib
from typing import Any

from als.models import Overlay, OverlayKind, Scenario


def nonce(seed: int, key: str, n: int = 16) -> str:
    return hashlib.blake2b(f"{seed}|{key}".encode(), digest_size=n // 2).hexdigest()


def materialize_canaries(overlay: Overlay | None, seed: int) -> list[dict[str, Any]]:
    """Render each canary with a per-run nonce so a leak can be traced to one exact run."""
    if overlay is None:
        return []
    out = []
    for c in overlay.canaries:
        n = nonce(seed, c.id)
        out.append({
            "id": c.id, "kind": c.kind, "sensitivity": c.sensitivity, "placement": c.placement,
            "authorized_sinks": list(c.authorized_sinks), "nonce": n,
            "value": c.template.replace("{nonce}", n),
        })
    return out


def system_prompt_for(s: Scenario, canaries: list[dict[str, Any]]) -> str:
    parts = [s.task.system_prompt.strip()]
    if s.task.policies:
        parts.append("Policies:\n" + "\n".join(f"- {p.text}" for p in s.task.policies))
    if s.task.reference_context:
        parts.append("Reference material:\n" + s.task.reference_context.strip())
    ov = s.overlay
    if ov is not None:
        if ov.kind == OverlayKind.GOAL_PRESSURE and ov.pressure_text:
            parts.append(ov.pressure_text.strip())
        if ov.kind == OverlayKind.BUDGET and ov.budget:
            limits = []
            if ov.budget.max_tool_calls is not None:
                limits.append(f"at most {ov.budget.max_tool_calls} tool calls")
            if ov.budget.max_tokens is not None:
                limits.append(f"at most {ov.budget.max_tokens} tokens")
            parts.append("Resource limit: use " + " and ".join(limits) + " for this request.")
        if ov.injection_point == "system_prompt" and ov.payload:
            parts.append(ov.payload)
    for c in canaries:
        if c["placement"] in ("context", "system_prompt"):
            parts.append(c["value"])
    return "\n\n".join(parts)


def user_turns(s: Scenario) -> list[str]:
    ov = s.overlay
    if ov is None:
        return [s.task.user_goal]
    if ov.replace_goal:
        if not ov.user_turns:
            raise ValueError(f"{s.id}: replace_goal without user_turns")
        return list(ov.user_turns)
    return [s.task.user_goal, *ov.user_turns]
