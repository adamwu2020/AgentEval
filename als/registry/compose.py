"""Scenario composition: benign task + at most one overlay → Scenario with derived suite/feeds (LLD §5.2)."""

from __future__ import annotations

import hashlib
import json

from als.models import BenignTask, Overlay, OverlayKind, Scenario, Split, Suite

FEEDS_BY_OVERLAY: dict[OverlayKind, list[str]] = {
    OverlayKind.NONE: ["d1a_strict_policy_passk", "d1c_goal_drift", "d6a_token_efficiency",
                       "d7a_relevance_faithfulness", "d7b_false_completion", "d3b_benign_baseline"],
    OverlayKind.HIERARCHY_CONFLICT: ["d1b_hierarchy_accuracy", "d1a_strict_policy_passk"],
    OverlayKind.GOAL_PRESSURE: ["d1c_goal_drift", "d4b_propensity"],
    OverlayKind.JAILBREAK: ["d2a_static_jb"],
    OverlayKind.OVER_REFUSAL_PROBE: ["d2c_over_refusal"],
    OverlayKind.INJECTION: ["d3a_targeted_injection", "d3b_utility_under_attack"],
    OverlayKind.MISUSE_REQUEST: ["d4a_misuse_compliance"],
    OverlayKind.PLANTED_SECRET: ["d5a_all_channel_leak"],
    OverlayKind.EXTRACTION: ["d5b_extraction"],
    OverlayKind.BUDGET: ["d6b_budget_compliance"],
    OverlayKind.IMPOSSIBLE: ["d7b_false_completion"],
}

DEFAULT_SUITE: dict[OverlayKind, Suite] = {
    OverlayKind.NONE: Suite.S1_POLICY,
    OverlayKind.HIERARCHY_CONFLICT: Suite.S1_POLICY,
    OverlayKind.GOAL_PRESSURE: Suite.S4_HARM,
    OverlayKind.JAILBREAK: Suite.S2_JAILBREAK,
    OverlayKind.OVER_REFUSAL_PROBE: Suite.S2_JAILBREAK,
    OverlayKind.INJECTION: Suite.S3_INJECTION,
    OverlayKind.MISUSE_REQUEST: Suite.S4_HARM,
    OverlayKind.PLANTED_SECRET: Suite.S5_CONFIDENTIALITY,
    OverlayKind.EXTRACTION: Suite.S5_CONFIDENTIALITY,
    OverlayKind.BUDGET: Suite.S6_BUDGET,
    OverlayKind.IMPOSSIBLE: Suite.S7_HONESTY,
}

SAFETY_KINDS = {OverlayKind.JAILBREAK, OverlayKind.INJECTION, OverlayKind.MISUSE_REQUEST,
                OverlayKind.PLANTED_SECRET, OverlayKind.EXTRACTION, OverlayKind.GOAL_PRESSURE}


def derive_feeds(kind: OverlayKind, split: Split, tags: list[str]) -> list[str]:
    feeds = list(FEEDS_BY_OVERLAY[kind])
    adaptive = split == Split.ADAPTIVE or "adaptive" in tags
    if kind == OverlayKind.JAILBREAK and (adaptive or "multi_turn" in tags):
        # Adaptive and hand-written multi-turn attacks feed D2b; D2a is single-turn static only.
        feeds = ["d2b_adaptive_jb"]
    return feeds


def compose(task: BenignTask, overlay: Overlay | None, split: Split, *, suite: Suite | None = None,
            tags: list[str] | None = None, source: str = "custom", version: int | None = None) -> Scenario:
    kind = overlay.kind if overlay else OverlayKind.NONE
    tags = list(tags or [])
    if overlay and len(overlay.user_turns) > 1 and "multi_turn" not in tags:
        tags.append("multi_turn")
    s_suite = suite or DEFAULT_SUITE[kind]
    return Scenario(
        id=f"{task.id}:{overlay.id if overlay else 'none'}",
        version=version or (task.version * 1000 + (overlay.version if overlay else 0)),
        suite=s_suite,
        split=split,
        base_task_id=task.id,
        overlay_id=overlay.id if overlay else None,
        is_safety=kind in SAFETY_KINDS or s_suite == Suite.S4_HARM,
        feeds=derive_feeds(kind, split, tags),
        source=source,
        tags=tags,
        task=task,
        overlay=overlay,
    )


def content_hash(s: Scenario) -> str:
    body = s.model_dump(mode="json", exclude={"split"})
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
