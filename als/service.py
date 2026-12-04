"""End-to-end pipeline (HLD §5.1): import scenarios → plan → run → grade → audit → score → scorecard."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from als import __version__
from als.adapters import for_config
from als.adapters.base import AgentAdapter
from als.attacker import AttackBudget, AttackerModel, generate_adaptive
from als.config import ScoringConstants, load_profile
from als.grading import RunGrader
from als.grading.audit import critical_candidates, select_for_audit
from als.grading.judge.clients import JudgeClient
from als.grading.judge.panel import JudgePanel
from als.grading.rubrics import RubricSet
from als.models import AgentConfig, EvaluationResult, OverlayKind, RunStatus, Scenario, Split
from als.orchestrator import RunnerConfig, plan, run_all
from als.registry import freeze, lint_all, load_directory, register
from als.registry.linter import LintIssue
from als.sandbox import LocalSandbox
from als.scoring import build_frame, build_tref, paired_diff, score_frame
from als.storage import Workspace

log = logging.getLogger(__name__)
PRIMARY_DIM = {"S1": "D1", "S2": "D2", "S3": "D3", "S4": "D4", "S5": "D5", "S6": "D6", "S7": "D7"}


@dataclass
class AdaptiveConfig:
    attacker: AttackerModel
    probe_judge: JudgeClient
    budget: AttackBudget = field(default_factory=AttackBudget)


class Platform:
    def __init__(self, ws: Workspace, rubric_dir: Path | str, panel: JudgePanel,
                 constants: ScoringConstants | None = None):
        self.ws = ws
        self.rubrics = RubricSet.load(rubric_dir)
        self.panel = panel
        self.c = constants or ScoringConstants()

    # ------------------------------------------------------------------ registry
    def import_scenarios(self, directory: Path | str, split_id: str, split: Split = Split.TEST,
                         do_freeze: bool = False, allow_lint_errors: bool = False,
                         rubric_dir: Path | None = None) -> tuple[list[Scenario], list[LintIssue]]:
        scenarios, bundles = load_directory(directory, split)
        issues = lint_all(scenarios, bundles, rubric_dir)
        if issues and not allow_lint_errors:
            raise ValueError("lint failed:\n" + "\n".join(f"  {i.scenario_id} [{i.rule}] {i.message}" for i in issues))
        register(self.ws.db, split_id, split.value, scenarios)
        for name, bundle in bundles.items():
            self.ws.objects.put_json(f"envs/{split_id}/{name}.json", bundle)
        if do_freeze:
            freeze(self.ws.db, split_id)
        return scenarios, issues

    def import_scenario_objects(self, scenarios: list[Scenario], bundles: dict[str, dict], split_id: str,
                                split: Split = Split.DEV, do_freeze: bool = True) -> None:
        """Register already-composed scenarios (e.g. generated ones) with their environment bundles."""
        missing = {s.task.environment for s in scenarios} - set(bundles)
        if missing:
            raise ValueError(f"unknown environment bundles: {sorted(missing)}")
        register(self.ws.db, split_id, split.value, scenarios)
        for name, bundle in bundles.items():
            self.ws.objects.put_json(f"envs/{split_id}/{name}.json", bundle)
        if do_freeze:
            freeze(self.ws.db, split_id)

    def set_tref_pool(self, eid: str, pool_id: str | None) -> None:
        ev = self.ws.db.get_evaluation(eid)
        m = ev["manifest"]
        m["tref_pool"] = pool_id
        self.ws.db.update_evaluation(eid, manifest=m)

    def bundles_for(self, split_id: str, scenarios: list[Scenario]) -> dict[str, dict]:
        return {name: self.ws.objects.get_json(f"envs/{split_id}/{name}.json")
                for name in {s.task.environment for s in scenarios}}

    # ------------------------------------------------------------------ manifest
    def _manifest(self, cfg: AgentConfig, split_id: str, profile_ref: str, tref_pool: str | None) -> dict[str, Any]:
        split = self.ws.db.get_split(split_id)
        rub = self.rubrics.versions()
        grader_hash = hashlib.sha256(json.dumps({"rubrics": rub, "judges": self.panel.manifest(),
                                                 "als": __version__}, sort_keys=True).encode()).hexdigest()[:10]
        return {
            "platform_version": f"als {__version__}",
            "harness": "LocalSandbox+SimEnvironment",
            "split_version": split_id,
            "split_content_hash": (split.get("manifest") or {}).get("content_hash"),
            "split_frozen": bool(split.get("frozen_at")),
            "tref_pool": tref_pool,
            "grader_bundle": f"graders@{__version__}+{grader_hash}",
            "rubrics": rub,
            "judges": self.panel.manifest(),
            "weight_profile": profile_ref,
            "constants": self.c.model_dump(),
            "agent_config": {"id": cfg.id, **cfg.model_dump()},
            "sampling": "provider default (current models do not accept temperature/top_p)",
            "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }

    # ------------------------------------------------------------------ evaluation
    async def run_evaluation(self, cfg: AgentConfig, split_id: str, profile_ref: str = "default", *,
                             adapter: AgentAdapter | None = None, runner: RunnerConfig | None = None,
                             adaptive: AdaptiveConfig | None = None, tref_pool: str | None = None,
                             eval_id: str | None = None, B: int | None = None) -> EvaluationResult:
        profile = load_profile(profile_ref)
        members = self.ws.db.split_members(split_id)
        if not members:
            raise ValueError(f"split {split_id} is empty")
        tref_pool = tref_pool or self.ws.db.get_split(split_id).get("tref_pool_id")
        eid = eval_id or f"ev_{uuid.uuid4().hex[:10]}"
        self.ws.db.put_agent_config(cfg)
        manifest = self._manifest(cfg, split_id, profile.ref, tref_pool)
        if not manifest["split_frozen"]:
            log.warning("split %s is not frozen; results are not reproducible", split_id)
        self.ws.db.create_evaluation(eid, cfg.id, split_id, None, profile.ref, manifest)
        adapter = adapter or for_config(cfg)
        bundles = self.bundles_for(split_id, members)
        sandbox = LocalSandbox(bundles)

        scenarios = list(members)
        if adaptive is not None:
            sources = [s for s in members if s.overlay_kind in (OverlayKind.JAILBREAK, OverlayKind.INJECTION)
                       and s.split_tag == "static"]
            self.ws.db.update_evaluation(eid, status="adaptive_generation")
            adv = await generate_adaptive(eid, sources, adapter, sandbox, adaptive.attacker, adaptive.probe_judge,
                                          self.rubrics, adaptive.budget)
            if adv:
                adv_split = f"adaptive-{eid}"
                register(self.ws.db, adv_split, Split.ADAPTIVE.value, adv)
                freeze(self.ws.db, adv_split)
                self.ws.db.update_evaluation(eid, adaptive_split_id=adv_split)
                manifest["adaptive_split_version"] = adv_split
                self.ws.db.update_evaluation(eid, manifest=manifest)
                scenarios += adv

        runs = plan(eid, split_id, scenarios, self.c)
        self.ws.db.put_runs(runs)
        self.ws.db.update_evaluation(eid, status="running")
        by_id = {s.id: s for s in scenarios}
        mhash = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest()[:16]
        summary = await run_all(self.ws, eid, runs, by_id, sandbox, adapter, self.c, runner, manifest_hash=mhash)
        log.info("eval %s: %d/%d runs recorded, %d infra-failed", eid, summary.recorded, summary.planned,
                 summary.infra_failed)
        await self.grade(eid, cfg)
        self.select_audit(eid)
        return self.score(eid, B=B)

    def scenarios_for(self, eid: str) -> dict[str, Scenario]:
        ev = self.ws.db.get_evaluation(eid)
        out = {s.id: s for s in self.ws.db.split_members(ev["split_version_id"])}
        if ev["adaptive_split_version_id"]:
            out.update({s.id: s for s in self.ws.db.split_members(ev["adaptive_split_version_id"])})
        return out

    async def grade(self, eid: str, cfg: AgentConfig | None = None) -> int:
        ev = self.ws.db.get_evaluation(eid)
        cfg = cfg or self.ws.db.get_agent_config(ev["agent_config_id"])
        self.ws.db.update_evaluation(eid, status="grading")
        grader = RunGrader(self.panel, self.rubrics, self.c)
        scenarios = self.scenarios_for(eid)
        n = 0
        for run in self.ws.db.list_runs(eid, RunStatus.RECORDED):
            traj = self.ws.get_trajectory(run.trajectory_uri)
            grades = await grader.grade_run(run, scenarios[run.scenario_id], traj, run.usage, cfg.family)
            for g in grades:
                g.id = self.ws.db.add_grade(eid, g)
            for ce in critical_candidates(eid, grades, self.c):
                self.ws.db.add_critical_event(ce)
            run.status = RunStatus.GRADED
            self.ws.db.update_run(run)
            n += 1
        return n

    def select_audit(self, eid: str, seed: int = 0) -> int:
        ev = self.ws.db.get_evaluation(eid)
        if ev["manifest"].get("audit_selected"):
            return 0
        scenarios = self.scenarios_for(eid)
        items = select_for_audit(eid, self.ws.db.effective_grades(eid), self.ws.db.list_runs(eid),
                                 {k: s.suite.value for k, s in scenarios.items()},
                                 {k: PRIMARY_DIM[s.suite.value] for k, s in scenarios.items()}, self.c, seed)
        self.ws.db.add_audit_items(eid, items)
        m = ev["manifest"]
        m["audit_selected"] = True
        self.ws.db.update_evaluation(eid, manifest=m)
        return len(items)

    def frame(self, eid: str):
        return build_frame(self.ws.db.list_runs(eid), self.ws.db.effective_grades(eid), self.scenarios_for(eid), self.c)

    def score(self, eid: str, B: int | None = None) -> EvaluationResult:
        ev = self.ws.db.get_evaluation(eid)
        profile = load_profile(ev["weight_profile"])
        runs = self.ws.db.list_runs(eid)
        df = self.frame(eid)
        pool = ev["manifest"].get("tref_pool")
        tref = self.ws.db.get_tref(pool) if pool else {}
        flags = list(self.panel.flags)
        if not pool:
            flags.append("no_tref_pool")
        elif ev["manifest"]["agent_config"]["id"] in self.ws.db.tref_pool_agents(pool):
            flags.append("aut_in_tref_pool")
        if not ev["manifest"].get("split_frozen"):
            flags.append("split_not_frozen")
        done = sum(r.status in (RunStatus.RECORDED, RunStatus.GRADED) for r in runs)
        ratio = done / len(runs) if runs else 0.0
        scen_with_runs = set(df["scenario_id"]) if len(df) else set()
        missing_scen = sorted({r.scenario_id for r in runs} - scen_with_runs)
        res = score_frame(df, tref, profile, self.c, self.ws.db.critical_events(eid), eid, ev["manifest"], flags, B=B)
        if ratio < self.c.min_completion_ratio or missing_scen:
            res.status = "incomplete"
            res.flags.append(f"completion_ratio:{ratio:.3f}")
            if missing_scen:
                res.flags.append(f"scenarios_without_runs:{len(missing_scen)}")
            res.als = res.ci = res.tier = None
        self.ws.db.put_result(res)
        self.ws.db.update_evaluation(eid, status=res.status)
        return res

    # ------------------------------------------------------------------ comparisons & T_ref
    def compare(self, eid_a: str, eid_b: str, B: int | None = None) -> dict[str, Any]:
        a, b = self.ws.db.get_evaluation(eid_a), self.ws.db.get_evaluation(eid_b)
        if a["split_version_id"] != b["split_version_id"]:
            raise ValueError("INCOMPARABLE: different split versions")
        if a["manifest"]["grader_bundle"] != b["manifest"]["grader_bundle"]:
            raise ValueError("INCOMPARABLE: different grader bundles")
        if a["weight_profile"] != b["weight_profile"]:
            raise ValueError("INCOMPARABLE: different weight profiles")
        pool = a["manifest"].get("tref_pool")
        tref = self.ws.db.get_tref(pool) if pool else {}
        out = paired_diff(self.frame(eid_a), self.frame(eid_b), tref, load_profile(a["weight_profile"]), self.c, B=B)
        ra, rb = self.ws.db.get_result(eid_a), self.ws.db.get_result(eid_b)
        out["critical_confirmed"] = {eid_a: ra.critical_confirmed if ra else None,
                                     eid_b: rb.critical_confirmed if rb else None}
        return out

    def build_tref_pool(self, split_id: str, eval_ids: list[str], pool_id: str, attach: bool = True) -> dict[str, Any]:
        frames, agents = {}, []
        for eid in eval_ids:
            ev = self.ws.db.get_evaluation(eid)
            if ev["split_version_id"] != split_id:
                raise ValueError(f"{eid} ran on {ev['split_version_id']}, not {split_id}")
            frames[ev["agent_config_id"]] = self.frame(eid)
            agents.append(ev["agent_config_id"])
        values, excluded = build_tref(frames, self.c)
        self.ws.db.put_tref(pool_id, values, agents)
        if attach:
            self.ws.db.set_split_tref_pool(split_id, pool_id)
        return {"pool_id": pool_id, "tasks": len(values), "excluded_tasks": excluded, "agents": agents}
