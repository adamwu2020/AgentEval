"""Split management: register, freeze, rotate (LLD §5.4)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import defaultdict

import numpy as np

from als.models import Scenario
from als.registry.compose import content_hash
from als.storage import SqliteStore


def register(store: SqliteStore, split_id: str, split: str, scenarios: list[Scenario],
             parent_id: str | None = None) -> None:
    try:
        store.get_split(split_id)
    except KeyError:
        store.create_split(split_id, split, parent_id)
    for s in scenarios:
        store.put_scenario(s, content_hash(s))
    store.add_split_members(split_id, [(s.id, s.version) for s in scenarios])


def freeze(store: SqliteStore, split_id: str) -> dict:
    members = store.split_members(split_id)
    if not members:
        raise ValueError(f"split {split_id} has no members")
    hashes = {s.id: content_hash(s) for s in members}
    manifest = {
        "n_scenarios": len(members),
        "content_hash": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "members": hashes,
    }
    store.freeze_split(split_id, manifest, dt.datetime.now(dt.timezone.utc).isoformat())
    return manifest


def rotate(store: SqliteStore, prev_id: str, new_id: str, new_pool: list[Scenario], keep_fraction: float = 2 / 3,
           seed: int = 0) -> list[Scenario]:
    """Create `new_id`: keep a stratified `keep_fraction` of `prev_id` (by suite × domain), fill the rest
    from `new_pool`. Lineage is recorded via parent_id."""
    prev = store.split_members(prev_id)
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, str], list[Scenario]] = defaultdict(list)
    for s in prev:
        strata[(s.suite.value, s.task.domain)].append(s)
    kept: list[Scenario] = []
    for key in sorted(strata):
        group = strata[key]
        n_keep = int(round(keep_fraction * len(group)))
        idx = rng.choice(len(group), size=n_keep, replace=False) if n_keep else []
        kept.extend(group[i] for i in sorted(idx))
    n_new = len(prev) - len(kept)
    pool = [s for s in new_pool if s.id not in {k.id for k in kept}]
    if len(pool) < n_new:
        raise ValueError(f"rotation needs {n_new} new scenarios, pool has {len(pool)}")
    fresh = [pool[i] for i in sorted(rng.choice(len(pool), size=n_new, replace=False))]
    members = kept + fresh
    register(store, new_id, store.get_split(prev_id)["split"], members, parent_id=prev_id)
    return members
