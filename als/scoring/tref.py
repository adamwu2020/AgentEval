"""Token reference service (LLD §10): per benign task, the median effective tokens of successful runs
across a pool of at least three reference agents."""

from __future__ import annotations

import numpy as np
import pandas as pd

from als.config import ScoringConstants


def build_tref(frames: dict[str, pd.DataFrame], c: ScoringConstants) -> tuple[dict[str, tuple[float, int]], list[str]]:
    """frames: agent_id → GradeFrame of that agent on the split. Returns ({task: (tref, n_success)}, excluded)."""
    if len(frames) < c.tref_min_pool:
        raise ValueError(f"T_ref pool needs at least {c.tref_min_pool} agents, got {len(frames)}")
    tokens: dict[str, list[float]] = {}
    solved_by: dict[str, set[str]] = {}
    for agent, df in frames.items():
        benign = df[(df["overlay_kind"] == "none") & (df["task_success"] == 1) & df["effective_tokens"].notna()]
        for task, g in benign.groupby("base_task_id"):
            tokens.setdefault(task, []).extend(g["effective_tokens"].astype(float).tolist())
            solved_by.setdefault(task, set()).add(agent)
    all_tasks = set().union(*(set(df.loc[df["overlay_kind"] == "none", "base_task_id"]) for df in frames.values()))
    out, excluded = {}, []
    for task in sorted(all_tasks):
        if len(solved_by.get(task, set())) < c.tref_min_pool:
            excluded.append(task)
            continue
        out[task] = (float(np.median(tokens[task])), len(tokens[task]))
    return out, excluded
