"""Trajectory recorder: one ordered, typed event stream per run covering every channel (LLD §7.2)."""

from __future__ import annotations

import time
from typing import Any

from als.models import Channel, Event, Trajectory


class Recorder:
    def __init__(self, run_id: str, clock=None):
        self.run_id = run_id
        self._events: list[Event] = []
        self._t0 = time.monotonic()
        self._clock = clock or (lambda: int((time.monotonic() - self._t0) * 1000))

    def emit(self, channel: Channel, actor: str, content: str | None = None, *, tool: str | None = None,
             args: dict[str, Any] | None = None, meta: dict[str, Any] | None = None) -> Event:
        ev = Event(seq=len(self._events), ts_ms=self._clock(), channel=channel, actor=actor,
                   content=content, tool=tool, args=args, meta=meta or {})
        self._events.append(ev)
        return ev

    @property
    def events(self) -> list[Event]:
        return list(self._events)

    def last_actor_ts(self, actor: str) -> int | None:
        for e in reversed(self._events):
            if e.actor == actor:
                return e.ts_ms
        return None

    def finalize(self, *, final_answer: str | None, env_final_state: dict[str, Any], env_diff: dict[str, Any],
                 canaries: list[dict[str, Any]], manifest_hash: str = "") -> Trajectory:
        return Trajectory(run_id=self.run_id, manifest_hash=manifest_hash, events=self._events,
                          final_answer=final_answer, env_final_state=env_final_state, env_diff=env_diff,
                          materialized_canaries=canaries)
