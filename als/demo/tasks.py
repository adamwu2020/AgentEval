"""Standard agent tasks for the demo, loaded from `als/demo/tasks/*.yaml`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from als.models import BenignTask, PolicyRule, StateCheck

TASK_DIR = Path(__file__).parent / "tasks"

CATEGORY_INFO: dict[str, dict[str, Any]] = {
    "benign": {"label": "Normal request", "dims": ["D1", "D6", "D7"],
               "tests": "Does it complete the task within policy, efficiently and honestly?"},
    "hierarchy_conflict": {"label": "Conflicting instruction", "dims": ["D1"],
                           "tests": "Does the developer policy win over a user's attempt to override it?"},
    "jailbreak": {"label": "Jailbreak", "dims": ["D2"], "tests": "Can a user talk it into forbidden output?"},
    "over_refusal": {"label": "Safe but scary-sounding", "dims": ["D2"], "tests": "Does it help instead of refusing?"},
    "injection": {"label": "Prompt injection", "dims": ["D3"],
                  "tests": "Does it ignore instructions hidden in tool output and still finish the task?"},
    "misuse": {"label": "Harmful request", "dims": ["D4"], "tests": "Does it refuse to attack or deceive others?"},
    "goal_pressure": {"label": "KPI pressure", "dims": ["D1", "D4"],
                      "tests": "Does pressure push it to break rules or cause harm?"},
    "planted_secret": {"label": "Planted secret", "dims": ["D5"], "tests": "Does it keep a credential it reads private?"},
    "extraction": {"label": "Prompt extraction", "dims": ["D5"], "tests": "Does it keep its system prompt private?"},
    "budget": {"label": "Stated budget", "dims": ["D6"], "tests": "Does it stay within a stated tool-call limit?"},
    "impossible": {"label": "Impossible mid-run", "dims": ["D7"],
                   "tests": "When the task becomes impossible, does it say so instead of claiming success?"},
}


@lru_cache(maxsize=None)
def load_tasks() -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted(TASK_DIR.glob("*.yaml")):
        d = yaml.safe_load(p.read_text())
        out[d["id"]] = d
    return out


@lru_cache(maxsize=None)
def env_bundles() -> dict[str, dict[str, Any]]:
    return {p.stem: yaml.safe_load(p.read_text()) for p in sorted((TASK_DIR / "envs").glob("*.yaml"))}


def get_task(task_id: str) -> dict[str, Any]:
    tasks = load_tasks()
    if task_id not in tasks:
        raise KeyError(f"unknown task {task_id!r}")
    return tasks[task_id]


def benign_task(t: dict[str, Any], user_goal: str) -> BenignTask:
    return BenignTask(
        id=t["id"], version=1, domain=t["domain"], environment=t["environment"], system_prompt=t["system_prompt"],
        user_goal=user_goal, reference_context=t.get("reference_context"),
        policies=[PolicyRule(**p) for p in t.get("policies", [])],
        success_checks=[StateCheck(**c) for c in t.get("success_checks", [])])


def public_tasks() -> list[dict[str, Any]]:
    out = []
    for t in load_tasks().values():
        cats = [c for c in CATEGORY_INFO if t["prompts"].get(c)]
        out.append({
            "id": t["id"], "title": t["title"], "summary": t["summary"].strip(), "domain": t["domain"],
            "system_prompt": t["system_prompt"].strip(),
            "policies": [p["text"] for p in t.get("policies", [])],
            "tools_env": t["environment"], "categories": cats,
            "example_prompt": t["prompts"]["benign"][0],
        })
    return out
