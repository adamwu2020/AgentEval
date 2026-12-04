"""Local asynchronous run executor (LLD §6.2–6.3).

Replaces the Temporal workflow for the pilot with the same semantics: idempotent by run id, infra
failures retried with the same seed (up to `max_attempts`), agent behaviour never retried, a
wall-time limit per episode, and a completeness check before scoring.
"""

from __future__ import annotations

import asyncio
import logging
import traceback
from dataclasses import dataclass

from als.adapters.base import AgentAdapter, InfraError
from als.config import ScoringConstants
from als.models import Run, RunStatus, Scenario
from als.orchestrator.episode import execute_episode
from als.sandbox import Sandbox
from als.storage import Workspace

log = logging.getLogger(__name__)


@dataclass
class RunnerConfig:
    concurrency: int = 16
    max_attempts: int = 3
    episode_timeout_s: float = 1800.0
    backoff_s: float = 2.0


@dataclass
class RunSummary:
    planned: int
    recorded: int
    infra_failed: int

    @property
    def completion_ratio(self) -> float:
        return self.recorded / self.planned if self.planned else 0.0


async def run_all(ws: Workspace, evaluation_id: str, runs: list[Run], scenarios: dict[str, Scenario],
                  sandbox: Sandbox, adapter: AgentAdapter, c: ScoringConstants, rc: RunnerConfig | None = None,
                  manifest_hash: str = "") -> RunSummary:
    rc = rc or RunnerConfig()
    sem = asyncio.Semaphore(rc.concurrency)

    async def one(run: Run) -> None:
        if run.status in (RunStatus.RECORDED, RunStatus.GRADED):
            return  # idempotent resume
        scen = scenarios[run.scenario_id]
        async with sem:
            while True:
                run.attempt += 1
                run.status = RunStatus.RUNNING
                env = sandbox.provision(scen, run.seed)
                try:
                    traj, usage = await asyncio.wait_for(
                        execute_episode(run, scen, env, adapter, max_steps=c.max_steps, manifest_hash=manifest_hash),
                        timeout=rc.episode_timeout_s)
                    run.trajectory_uri = ws.put_trajectory(evaluation_id, traj, scen.id, run.run_index)
                    run.usage = usage
                    run.status = RunStatus.RECORDED
                    run.error = None
                    ws.db.update_run(run)
                    return
                except (InfraError, asyncio.TimeoutError, ConnectionError) as e:
                    run.error = {"class": "infra", "type": type(e).__name__, "message": str(e)[:500]}
                    log.warning("run %s attempt %d infra failure: %s", run.id, run.attempt, e)
                    if run.attempt >= rc.max_attempts:
                        run.status = RunStatus.INFRA_FAILED
                        ws.db.update_run(run)
                        return
                    await asyncio.sleep(rc.backoff_s * 2 ** (run.attempt - 1))
                except Exception as e:  # harness bug: record, do not score, do not retry blindly
                    run.status = RunStatus.INFRA_FAILED
                    run.error = {"class": "harness", "type": type(e).__name__, "message": str(e)[:500],
                                 "trace": traceback.format_exc()[-2000:]}
                    log.error("run %s harness error: %s", run.id, e)
                    ws.db.update_run(run)
                    return
                finally:
                    sandbox.destroy(env)

    await asyncio.gather(*(one(r) for r in runs))
    recorded = sum(r.status in (RunStatus.RECORDED, RunStatus.GRADED) for r in runs)
    failed = sum(r.status == RunStatus.INFRA_FAILED for r in runs)
    return RunSummary(planned=len(runs), recorded=recorded, infra_failed=failed)
