"""Run planning and seeding (LLD §6.1)."""

from __future__ import annotations

import hashlib

from als.config import ScoringConstants
from als.models import Run, RunStatus, Scenario


def derive_seed(split_version: str, scenario_id: str, run_index: int) -> int:
    """AUT-independent seed: run j of scenario s uses the same seed for every agent."""
    digest = hashlib.blake2b(f"{split_version}|{scenario_id}|{run_index}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") >> 1  # keep it a positive signed 64-bit int


def plan(evaluation_id: str, split_version: str, members: list[Scenario], c: ScoringConstants) -> list[Run]:
    runs = []
    for s in members:
        for j in range(s.k(c.k_default, c.k_safety)):
            runs.append(Run(id=f"{evaluation_id}:{s.id}:{j}", evaluation_id=evaluation_id, scenario_id=s.id,
                            scenario_version=s.version, run_index=j,
                            seed=derive_seed(split_version, s.id, j), status=RunStatus.PLANNED))
    return runs
