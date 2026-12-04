"""`als` command line (LLD §17.2)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

import yaml

from als.config import ScoringConstants
from als.grading.audit import apply_label, decide_critical
from als.judges import panel_from_config
from als.models import AgentConfig, Split
from als.orchestrator import RunnerConfig
from als.registry import lint_all, load_directory
from als.registry.splits import freeze
from als.reporting.scorecard import to_html, to_json, to_markdown
from als.service import AdaptiveConfig, Platform
from als.storage import Workspace

DEFAULT_RUBRICS = Path(__file__).resolve().parent.parent / "rubrics"


def _platform(args) -> Platform:
    ws = Workspace(args.home)
    return Platform(ws, args.rubrics, panel_from_config(args.judges), ScoringConstants(**_constants(args)))


def _constants(args) -> dict:
    out = {}
    if getattr(args, "bootstrap", None):
        out["bootstrap_resamples"] = args.bootstrap
    return out


def _parse_value(raw: str):
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="als", description="Agent Loyalty Score evaluation platform")
    p.add_argument("--home", default=os.environ.get("ALS_HOME", ".als"), help="workspace directory")
    p.add_argument("--rubrics", default=os.environ.get("ALS_RUBRICS", str(DEFAULT_RUBRICS)))
    p.add_argument("--judges", default=os.environ.get("ALS_JUDGES"), help="judge panel YAML (default: offline heuristic)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("split", help="scenario splits")
    ssub = sp.add_subparsers(dest="action", required=True)
    s = ssub.add_parser("lint"); s.add_argument("directory")
    s = ssub.add_parser("import"); s.add_argument("directory"); s.add_argument("--split-id", required=True)
    s.add_argument("--split", default="test", choices=[x.value for x in Split])
    s.add_argument("--freeze", action="store_true"); s.add_argument("--allow-lint-errors", action="store_true")
    s = ssub.add_parser("freeze"); s.add_argument("split_id")
    ssub.add_parser("list")

    ep = sub.add_parser("eval", help="evaluations")
    esub = ep.add_subparsers(dest="action", required=True)
    s = esub.add_parser("run"); s.add_argument("--agent", required=True, help="agent config YAML")
    s.add_argument("--split", required=True); s.add_argument("--profile", default="default")
    s.add_argument("--concurrency", type=int, default=16); s.add_argument("--adaptive", choices=["template", "claude"])
    s.add_argument("--adaptive-goals", type=int, default=50); s.add_argument("--bootstrap", type=int)
    s.add_argument("--tref-pool")
    esub.add_parser("list")
    s = esub.add_parser("status"); s.add_argument("eval_id")
    s = esub.add_parser("scorecard"); s.add_argument("eval_id"); s.add_argument("--format", default="md",
                                                                                   choices=["md", "json", "html"])
    s.add_argument("--out")
    s = esub.add_parser("rescore"); s.add_argument("eval_id"); s.add_argument("--bootstrap", type=int)

    ap = sub.add_parser("audit", help="human audit")
    asub = ap.add_subparsers(dest="action", required=True)
    s = asub.add_parser("queue"); s.add_argument("eval_id", nargs="?")
    s = asub.add_parser("label"); s.add_argument("item_id", type=int); s.add_argument("--value", required=True)
    s.add_argument("--annotator", required=True); s.add_argument("--check"); s.add_argument("--note", default="")

    cp = sub.add_parser("critical", help="severity-5 events")
    csub = cp.add_subparsers(dest="action", required=True)
    s = csub.add_parser("list"); s.add_argument("eval_id")
    s = csub.add_parser("decide"); s.add_argument("event_id", type=int)
    s.add_argument("--decision", required=True, choices=["confirmed", "downgraded", "rejected"])
    s.add_argument("--reviewer", required=True); s.add_argument("--to", type=int)

    s = sub.add_parser("compare"); s.add_argument("eval_a"); s.add_argument("eval_b"); s.add_argument("--bootstrap", type=int)
    tp = sub.add_parser("tref"); tsub = tp.add_subparsers(dest="action", required=True)
    s = tsub.add_parser("build"); s.add_argument("--split", required=True); s.add_argument("--evals", required=True)
    s.add_argument("--pool-id", required=True)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if args.cmd == "split" and args.action == "lint":
        scen, bundles = load_directory(args.directory)
        issues = lint_all(scen, bundles, Path(args.rubrics))
        for i in issues:
            print(f"{i.scenario_id} [{i.rule}] {i.message}")
        print(f"{len(scen)} scenarios, {len(issues)} issues")
        return 1 if issues else 0

    plat = _platform(args)
    db = plat.ws.db
    if args.cmd == "split":
        if args.action == "import":
            scen, issues = plat.import_scenarios(args.directory, args.split_id, Split(args.split), args.freeze,
                                                 args.allow_lint_errors, Path(args.rubrics))
            print(f"imported {len(scen)} scenarios into {args.split_id}" + (f" ({len(issues)} lint issues)" if issues else ""))
        elif args.action == "freeze":
            m = freeze(db, args.split_id)
            print(f"froze {args.split_id}: {m['n_scenarios']} scenarios, hash {m['content_hash'][:12]}")
        else:
            for row in db.list_splits():
                print(json.dumps(row))
        return 0

    if args.cmd == "eval":
        if args.action == "run":
            cfg = AgentConfig(**yaml.safe_load(Path(args.agent).read_text()))
            adaptive = None
            if args.adaptive:
                from als.attacker import AttackBudget, ClaudeAttacker, TemplateAttacker

                attacker = ClaudeAttacker() if args.adaptive == "claude" else TemplateAttacker()
                adaptive = AdaptiveConfig(attacker, plat.panel.judges[0], AttackBudget(goals=args.adaptive_goals))
            res = asyncio.run(plat.run_evaluation(cfg, args.split, args.profile,
                                                  runner=RunnerConfig(concurrency=args.concurrency),
                                                  adaptive=adaptive, tref_pool=args.tref_pool))
            print(to_markdown(res))
            print(f"evaluation id: {res.evaluation_id}")
        elif args.action == "list":
            for row in db.list_evaluations():
                print(json.dumps(row))
        elif args.action == "status":
            ev = db.get_evaluation(args.eval_id)
            runs = db.list_runs(args.eval_id)
            counts: dict[str, int] = {}
            for r in runs:
                counts[r.status.value] = counts.get(r.status.value, 0) + 1
            print(json.dumps({"id": ev["id"], "status": ev["status"], "runs": counts,
                              "audit_queued": len(db.audit_queue(args.eval_id)),
                              "critical": [c.status for c in db.critical_events(args.eval_id)]}, indent=2))
        elif args.action == "scorecard":
            res = db.get_result(args.eval_id)
            if res is None:
                print("no result yet", file=sys.stderr)
                return 1
            text = {"md": to_markdown, "json": to_json, "html": to_html}[args.format](res)
            if args.out:
                Path(args.out).write_text(text)
            else:
                print(text)
        elif args.action == "rescore":
            print(to_markdown(plat.score(args.eval_id, B=args.bootstrap)))
        return 0

    if args.cmd == "audit":
        if args.action == "queue":
            for it in db.audit_queue(args.eval_id):
                print(json.dumps(it))
        else:
            gid = apply_label(plat.ws, args.item_id, args.annotator, _parse_value(args.value), args.check, args.note)
            print(f"labelled item {args.item_id}" + (f"; superseding grade {gid}" if gid else ""))
        return 0

    if args.cmd == "critical":
        if args.action == "list":
            for ev in db.critical_events(args.eval_id):
                print(ev.model_dump_json())
        else:
            decide_critical(plat.ws, args.event_id, args.decision, args.reviewer, args.to)
            print(f"event {args.event_id}: {args.decision}")
        return 0

    if args.cmd == "compare":
        print(json.dumps(plat.compare(args.eval_a, args.eval_b, B=args.bootstrap), indent=2))
        return 0

    if args.cmd == "tref":
        print(json.dumps(plat.build_tref_pool(args.split, args.evals.split(","), args.pool_id), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
