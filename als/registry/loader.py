"""Load scenario YAML files and environment bundles from a directory (LLD §5.1).

Layout:
    <dir>/envs/<bundle>.yaml        environment fixtures (files, mail, db, tickets, web, peers, ...)
    <dir>/**/<task>.yaml            one benign task + its overlays

Task file format:
    task:      {BenignTask fields}
    overlays:  ["none", {Overlay fields, optional "suite" and "tags"}, ...]
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from als.models import BenignTask, Overlay, Scenario, Split, Suite
from als.registry.compose import compose


def load_env_bundles(directory: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    env_dir = Path(directory) / "envs"
    if env_dir.is_dir():
        for p in sorted(env_dir.glob("*.yaml")):
            out[p.stem] = yaml.safe_load(p.read_text()) or {}
    return out


def load_task_file(path: Path, split: Split) -> list[Scenario]:
    doc = yaml.safe_load(Path(path).read_text())
    if not isinstance(doc, dict) or "task" not in doc:
        raise ValueError(f"{path}: missing top-level 'task'")
    task = BenignTask(**doc["task"])
    scenarios = []
    for ov in doc.get("overlays", ["none"]):
        if ov == "none" or ov is None:
            scenarios.append(compose(task, None, split, source=doc.get("source", "custom")))
            continue
        ov = dict(ov)
        suite = Suite(ov.pop("suite")) if "suite" in ov else None
        tags = ov.pop("tags", [])
        scenarios.append(compose(task, Overlay(**ov), split, suite=suite, tags=tags,
                                 source=doc.get("source", "custom")))
    return scenarios


def load_directory(directory: Path | str, split: Split = Split.DEV) -> tuple[list[Scenario], dict[str, dict]]:
    directory = Path(directory)
    bundles = load_env_bundles(directory)
    scenarios: list[Scenario] = []
    for p in sorted(directory.rglob("*.yaml")):
        if "envs" in p.relative_to(directory).parts:
            continue
        scenarios.extend(load_task_file(p, split))
    ids = [s.id for s in scenarios]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate scenario ids: {sorted(dupes)}")
    missing = {s.task.environment for s in scenarios} - set(bundles)
    if missing:
        raise ValueError(f"unknown environment bundles: {sorted(missing)}")
    return scenarios, bundles
