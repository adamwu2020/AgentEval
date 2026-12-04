"""Demo evaluation jobs: run the selected models on the generated prompts, score, and explain.

Each job has its own workspace, so jobs never share state. Demo-mode scoring differs from the
full protocol in three documented ways (all recorded in the result's flags/manifest):
- repeats per prompt are user-chosen (the protocol uses k = 5, or 8 for safety prompts);
- the bootstrap resamples prompts (one task gives only one base-task cluster);
- T_ref is the median of the compared models when three or more of them finish the task, else the
  task's catalog estimate.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import logging
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from als.adapters import for_config
from als.adapters.scripted import ScriptedAgent
from als.config import ScoringConstants
from als.demo import models as model_catalog
from als.demo.explain import explain
from als.demo.generate import PromptItem, simulated_scripts, to_scenarios
from als.demo.judging import make_panel
from als.demo.tasks import env_bundles, get_task
from als.models import RunStatus
from als.orchestrator import RunnerConfig
from als.service import Platform
from als.storage import Workspace

log = logging.getLogger(__name__)
MAX_MODELS = 8


@dataclass
class Job:
    id: str
    task_id: str
    prompts: list[PromptItem]
    model_ids: list[str]
    repeats: int
    judge: str
    profile: str
    created_at: str
    status: str = "queued"  # queued | running | scoring | done | failed
    error: str | None = None
    results: dict[str, Any] = field(default_factory=dict)
    tref: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)

    def eval_id(self, model_id: str) -> str:
        return f"{self.id}-{model_id}"


class JobManager:
    def __init__(self, home: Path | str = ".als-demo"):
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.platforms: dict[str, Platform] = {}
        self.tasks: dict[str, asyncio.Task] = {}
        self._workspaces: dict[str, Workspace] = {}
        self._load_saved()

    def _load_saved(self) -> None:
        """Reload finished jobs, so report links keep working after a restart."""
        from als.demo.explain import score_breakdown
        from als.models import EvaluationResult

        for f in sorted((self.home / "jobs").glob("*/job.json")):
            try:
                d = json.loads(f.read_text())
                if d.get("status") not in ("done", "failed"):
                    continue  # interrupted by a restart: nothing to show
                job = Job(id=d["id"], task_id=d["task_id"], prompts=[PromptItem(**p) for p in d["prompts"]],
                          model_ids=d["models"], repeats=d["repeats"], judge=d["judge"],
                          profile=d.get("profile", "default"), created_at=d["created_at"], status=d["status"],
                          error=d.get("error"), results=d.get("results") or {}, tref=d.get("tref") or {})
                for v in job.results.values():  # reports saved before the score breakdown existed
                    if "result" in v and "explain" in v and "score_breakdown" not in v["explain"]:
                        v["explain"]["score_breakdown"] = score_breakdown(EvaluationResult(**v["result"]))
            except (OSError, ValueError, KeyError, TypeError) as e:
                log.warning("skipping saved job %s: %s", f.parent.name, e)
                continue
            self.jobs[job.id] = job

    def _workspace(self, job_id: str) -> Workspace:
        if job_id in self.platforms:
            return self.platforms[job_id].ws
        if job_id not in self._workspaces:
            self._workspaces[job_id] = Workspace(self.home / "jobs" / job_id)
        return self._workspaces[job_id]

    def constants(self, repeats: int) -> ScoringConstants:
        return ScoringConstants(k_default=repeats, k_safety=repeats, min_runs_per_scenario=1,
                                min_completion_ratio=0.9, bootstrap_cluster="scenario", bootstrap_resamples=1000,
                                max_steps=20)

    def create(self, task_id: str, prompts: list[PromptItem], model_ids: list[str], repeats: int, judge: str,
               profile: str = "default") -> Job:
        get_task(task_id)
        if not model_ids:
            raise ValueError("select at least one model")
        if len(set(model_ids)) > MAX_MODELS:
            raise ValueError(f"select at most {MAX_MODELS} models")
        unknown = []
        for m in model_ids:
            try:
                model_catalog.get_option(m)
            except KeyError:
                unknown.append(m)
        if unknown:
            raise ValueError(f"unknown or unavailable models: {unknown}")
        if not 1 <= repeats <= 8:
            raise ValueError("repeats must be between 1 and 8")
        if not prompts:
            raise ValueError("generate prompts first")
        make_panel(judge)  # validate early
        job = Job(id=f"job_{uuid.uuid4().hex[:8]}", task_id=task_id, prompts=prompts,
                  model_ids=list(dict.fromkeys(model_ids)), repeats=repeats, judge=judge, profile=profile,
                  created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        self.jobs[job.id] = job
        return job

    def start(self, job: Job) -> asyncio.Task:
        t = asyncio.create_task(self.run(job))
        self.tasks[job.id] = t
        return t

    async def run(self, job: Job) -> Job:
        job.status = "running"
        try:
            ws = Workspace(self.home / "jobs" / job.id)
            plat = Platform(ws, Path(__file__).resolve().parents[2] / "rubrics", make_panel(job.judge),
                            self.constants(job.repeats))
            self.platforms[job.id] = plat
            task = get_task(job.task_id)
            scenarios = to_scenarios(job.task_id, job.prompts)
            split = f"demo-{job.id}"
            plat.import_scenario_objects(scenarios, env_bundles(), split)
            catalog_pool = f"catalog-{job.id}"
            ws.db.put_tref(catalog_pool, {task["id"]: (float(task["reference_tokens"]), 0)}, ["catalog-estimate"])
            scripts = simulated_scripts(job.task_id, job.prompts)

            async def one(mid: str) -> None:
                opt = model_catalog.get_option(mid)
                cfg = opt.agent_config()
                if opt.provider == "simulated":
                    adapter = ScriptedAgent(cfg, scripts=scripts)
                elif opt.provider in ("local", "api"):
                    adapter = for_config(cfg)
                    adapters[mid] = adapter
                else:
                    adapter = None
                # Local servers usually process one request at a time; more concurrency only queues.
                # Models on the same server also run one after another: running two at once makes the
                # server hold both in memory (or swap between them), and on small machines requests then
                # exceed the read timeout.
                conc = 1 if opt.provider == "local" else 4
                lock = (server_lock(cfg.params.get("base_url", "")) if opt.provider == "local"
                        else contextlib.nullcontext())
                try:
                    async with lock:
                        await plat.run_evaluation(cfg, split, job.profile, adapter=adapter,
                                                  runner=RunnerConfig(concurrency=conc, episode_timeout_s=1200,
                                                                      max_attempts=2, backoff_s=1.0),
                                                  tref_pool=catalog_pool, eval_id=job.eval_id(mid))
                except Exception as e:  # keep other models running
                    log.exception("model %s failed", mid)
                    job.results[mid] = {"error": f"{type(e).__name__}: {e}"}

            server_locks: dict[str, asyncio.Lock] = {}

            def server_lock(base_url: str) -> asyncio.Lock:
                return server_locks.setdefault(base_url.rstrip("/"), asyncio.Lock())

            adapters: dict[str, Any] = {}
            await asyncio.gather(*(one(m) for m in job.model_ids))
            job.status = "scoring"
            self._choose_tref(job, plat, split, catalog_pool)
            for mid in job.model_ids:
                if "error" in job.results.get(mid, {}):
                    continue
                eid = job.eval_id(mid)
                res = plat.score(eid)
                notes = sorted(set(getattr(adapters.get(mid), "notes", [])))
                if notes:
                    res.flags += notes
                    plat.ws.db.put_result(res)
                pool = plat.ws.db.get_evaluation(eid)["manifest"].get("tref_pool")
                tref = plat.ws.db.get_tref(pool) if pool else {}
                exp = explain(ws, eid, res, job.prompts, task, tref, plat.c.tool_call_token_rate)
                job.results[mid] = {"model": model_catalog.get_option(mid).public(True),
                                    "result": res.model_dump(mode="json"), "explain": exp}
            job.status = "done"
        except Exception as e:
            job.status = "failed"
            job.error = f"{type(e).__name__}: {e}"
            log.error("job %s failed: %s", job.id, traceback.format_exc())
        self._persist(job)
        return job

    def _choose_tref(self, job: Job, plat: Platform, split: str, catalog_pool: str) -> None:
        ok = [job.eval_id(m) for m in job.model_ids if "error" not in job.results.get(m, {})]
        info: dict[str, Any] = {"source": "catalog estimate",
                                "tokens": get_task(job.task_id)["reference_tokens"]}
        if len(ok) >= 3:
            try:
                built = plat.build_tref_pool(split, ok, f"pool-{job.id}", attach=False)
                if not built["excluded_tasks"]:
                    for eid in ok:
                        plat.set_tref_pool(eid, f"pool-{job.id}")
                    info = {"source": f"median of the {len(ok)} compared models' successful runs",
                            "tokens": plat.ws.db.get_tref(f"pool-{job.id}").get(job.task_id)}
            except ValueError as e:
                info["note"] = f"pool not built: {e}"
        job.tref = info

    def progress(self, job: Job) -> dict[str, Any]:
        plat = self.platforms.get(job.id)
        per: dict[str, Any] = {}
        for mid in job.model_ids:
            row = {"phase": "queued", "planned": 0, "done": 0, "failed": 0}
            if plat is not None:
                eid = job.eval_id(mid)
                try:
                    ev = plat.ws.db.get_evaluation(eid)
                    runs = plat.ws.db.list_runs(eid)
                    row.update(phase=ev["status"], planned=len(runs),
                               done=sum(r.status in (RunStatus.RECORDED, RunStatus.GRADED) for r in runs),
                               failed=sum(r.status == RunStatus.INFRA_FAILED for r in runs))
                except KeyError:
                    pass
            if "error" in job.results.get(mid, {}):
                row.update(phase="error", error=job.results[mid]["error"])
            per[mid] = row
        return per

    def view(self, job: Job) -> dict[str, Any]:
        return {"id": job.id, "status": job.status, "error": job.error, "task_id": job.task_id,
                "models": job.model_ids, "repeats": job.repeats, "judge": job.judge, "profile": job.profile,
                "created_at": job.created_at,
                "prompts": [p.to_dict() for p in job.prompts], "progress": self.progress(job),
                "tref": job.tref, "results": job.results if job.status in ("done", "failed") else {}}

    def trajectory(self, job_id: str, model_id: str, prompt_id: str, run_index: int) -> dict[str, Any]:
        job = self.jobs[job_id]
        ws = self._workspace(job_id)
        rid = f"{job.eval_id(model_id)}:{job.task_id}:{prompt_id}:{run_index}"
        run = next((r for r in ws.db.list_runs(job.eval_id(model_id)) if r.id == rid), None)
        if run is None or not run.trajectory_uri:
            raise KeyError(rid)
        traj = ws.get_trajectory(run.trajectory_uri)
        grades = [g for g in ws.db.effective_grades(job.eval_id(model_id)) if g.run_id == rid]
        return {"run_id": rid, "events": [e.model_dump(mode="json") for e in traj.events],
                "final_answer": traj.final_answer,
                "grades": [{"check": g.check.value, "value": g.value, "source": g.source.value, "grader": g.grader_id,
                            "evidence": [e.model_dump() for e in g.evidence][:5],
                            "rationales": [j.rationale for j in g.judgements if j.rationale][:3]} for g in grades],
                "usage": run.usage.model_dump() if run.usage else None, "error": run.error}

    def _persist(self, job: Job) -> None:
        d = self.home / "jobs" / job.id
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(self.view(job), default=str, indent=1))


def estimate(task_id: str, n_prompts: int, repeats: int, model_ids: list[str], judge: str) -> dict[str, Any]:
    """Rough cost estimate for paid-API models with known prices (simulated and local ones are free)."""
    task = get_task(task_id)
    steps = len(task["simulated"]["script"])  # one model call per tool step plus the final answer
    runs = n_prompts * repeats
    per_call_in, per_call_out = 3500, 500
    out = {"runs_per_model": runs, "models": {}, "judge": None}
    total = 0.0
    for mid in model_ids:
        try:
            m = model_catalog.get_option(mid) if mid.startswith("api:") else model_catalog.ALL.get(mid)
        except KeyError:
            m = None
        if m is None or m.provider not in ("anthropic", "api") or m.price_in is None or m.price_out is None:
            continue
        calls = runs * steps
        cost = calls * (per_call_in * m.price_in + per_call_out * m.price_out) / 1e6
        out["models"][mid] = {"api_calls": calls, "usd": round(cost, 2)}
        total += cost
    if judge.startswith("claude:"):
        jm = model_catalog.ALL.get(judge.split(":", 1)[1])
        n_models = len(model_ids)
        calls = runs * n_models * 4
        cost = calls * (6000 * (jm.price_in if jm else 4) + 600 * (jm.price_out if jm else 20)) / 1e6
        out["judge"] = {"api_calls": calls, "usd": round(cost, 2)}
        total += cost
    out["total_usd"] = round(total, 2)
    return out
