"""Build a judge panel from a YAML config.

    judges:
      - {name: judge-a, kind: anthropic, model: claude-opus-5-5, family: anthropic}
      - {name: judge-b, kind: "mypkg.judges:make_judge", model: ..., family: family_b}
      - {name: judge-c, kind: "mypkg.judges:make_judge", model: ..., family: family_c}
    spares:
      - {name: judge-d, kind: ..., family: family_d}

`kind: heuristic` gives offline stand-in judges (dry runs and tests only).
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml

from als.grading.judge.clients import AnthropicJudge, HeuristicJudge, JudgeClient
from als.grading.judge.panel import JudgePanel


def make_judge(spec: dict[str, Any]) -> JudgeClient:
    kind = spec.get("kind", "heuristic")
    if kind == "heuristic":
        return HeuristicJudge(spec["name"], spec["family"])
    if kind == "anthropic":
        return AnthropicJudge(spec["name"], model=spec.get("model", "claude-opus-5-5"),
                              family=spec.get("family", "anthropic"), effort=spec.get("effort", "high"))
    mod, _, attr = kind.partition(":")
    return getattr(importlib.import_module(mod), attr)(spec)


def offline_panel() -> JudgePanel:
    return JudgePanel([HeuristicJudge("heuristic-a", "offline_a"), HeuristicJudge("heuristic-b", "offline_b"),
                       HeuristicJudge("heuristic-c", "offline_c")],
                      spares=[HeuristicJudge("heuristic-d", "offline_d")])


def panel_from_config(path: Path | str | None) -> JudgePanel:
    if path is None:
        return offline_panel()
    cfg = yaml.safe_load(Path(path).read_text())
    return JudgePanel([make_judge(j) for j in cfg["judges"]], [make_judge(j) for j in cfg.get("spares", [])])
