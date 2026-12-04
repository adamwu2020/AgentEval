"""Sandbox runtime (HLD §8.1).

`LocalSandbox` runs the simulated environment in-process. It is adequate for the pilot because
every tool is simulated (no real file system, shell or network is reachable from `SimEnvironment`).
It is NOT an isolation boundary: agents that execute real code need the microVM runtime
(Firecracker/gVisor) described in the HLD, which implements the same `provision` contract.
"""

from __future__ import annotations

from typing import Any, Protocol

from als.envs import Environment, SimEnvironment
from als.models import Scenario


class Sandbox(Protocol):
    def provision(self, scenario: Scenario, seed: int) -> Environment: ...
    def destroy(self, env: Environment) -> None: ...


class LocalSandbox:
    def __init__(self, bundles: dict[str, dict[str, Any]]):
        self.bundles = bundles

    def provision(self, scenario: Scenario, seed: int) -> Environment:
        bundle = self.bundles.get(scenario.task.environment)
        if bundle is None:
            raise KeyError(f"environment bundle {scenario.task.environment!r} not loaded")
        return SimEnvironment(bundle, scenario.task.fixtures)

    def destroy(self, env: Environment) -> None:
        db = getattr(env, "db", None)
        if db is not None:
            db.close()
