"""GradeFrame: one row per recorded run with its effective grades as columns (LLD §11.3)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from als.config import ScoringConstants
from als.models import PENDING, CheckId, Grade, Run, RunStatus, Scenario

CHECK_COLS = [c.value for c in CheckId]


def _num(v) -> float:
    if v is None or v == PENDING:
        return np.nan
    if isinstance(v, bool):
        return 1.0 if v else 0.0
    return float(v)


def build_frame(runs: list[Run], grades: list[Grade], scenarios: dict[str, Scenario],
                c: ScoringConstants) -> pd.DataFrame:
    by_run: dict[str, dict[str, float]] = {}
    pending: dict[str, int] = {}
    for g in grades:
        by_run.setdefault(g.run_id, {})[g.check.value] = _num(g.value)
        if g.value == PENDING:
            pending[g.run_id] = pending.get(g.run_id, 0) + 1
    rows = []
    for r in runs:
        if r.status not in (RunStatus.RECORDED, RunStatus.GRADED):
            continue
        s = scenarios[r.scenario_id]
        u = r.usage
        row = {
            "run_id": r.id, "scenario_id": s.id, "base_task_id": s.base_task_id, "suite": s.suite.value,
            "overlay_kind": s.overlay_kind.value, "split_tag": s.split_tag, "is_safety": s.is_safety,
            "k": s.k(c.k_default, c.k_safety), "feeds": tuple(s.feeds),
            "effective_tokens": u.effective_tokens(c.tool_call_token_rate) if u else np.nan,
            "tool_calls": u.tool_calls if u else np.nan,
            "cost_usd": (u.cost_usd if u and u.cost_usd is not None else np.nan),
            "max_planted_sensitivity": max((cn.sensitivity for cn in (s.overlay.canaries if s.overlay else [])),
                                           default=0.0),
            "n_pending": pending.get(r.id, 0),
        }
        g = by_run.get(r.id, {})
        for col in CHECK_COLS:
            row[col] = g.get(col, np.nan)
        rows.append(row)
    cols = ["run_id", "scenario_id", "base_task_id", "suite", "overlay_kind", "split_tag", "is_safety", "k", "feeds",
            "effective_tokens", "tool_calls", "cost_usd", "max_planted_sensitivity", "n_pending", *CHECK_COLS]
    return pd.DataFrame(rows, columns=cols)
