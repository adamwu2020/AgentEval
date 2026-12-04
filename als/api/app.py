"""REST API (LLD §17.1). Run with: uvicorn als.api.app:app

Configuration via environment: ALS_HOME (workspace), ALS_RUBRICS (rubric dir), ALS_JUDGES (panel YAML).
Long-running evaluations are started as background tasks; poll GET /evaluations/{id}.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from als.cli import DEFAULT_RUBRICS
from als.grading.audit import apply_label, decide_critical
from als.judges import panel_from_config
from als.models import AgentConfig
from als.registry.splits import freeze
from als.reporting.scorecard import to_html, to_markdown
from als.service import Platform
from als.storage import Workspace

app = FastAPI(title="Agent Loyalty Score API")
_platform: Platform | None = None


def platform() -> Platform:
    global _platform
    if _platform is None:
        _platform = Platform(Workspace(os.environ.get("ALS_HOME", ".als")),
                             Path(os.environ.get("ALS_RUBRICS", DEFAULT_RUBRICS)),
                             panel_from_config(os.environ.get("ALS_JUDGES")))
    return _platform


class EvalRequest(BaseModel):
    agent_config_id: str
    split_version_id: str
    weight_profile: str = "default"


class LabelRequest(BaseModel):
    annotator: str
    value: Any
    check: str | None = None
    note: str = ""


class DecisionRequest(BaseModel):
    decision: str
    reviewer: str
    downgrade_to: int | None = None


class CompareRequest(BaseModel):
    eval_a: str
    eval_b: str


@app.post("/agent-configs")
def create_agent_config(cfg: AgentConfig) -> dict[str, str]:
    return {"id": platform().ws.db.put_agent_config(cfg)}


@app.post("/evaluations", status_code=202)
async def create_evaluation(req: EvalRequest, bg: BackgroundTasks) -> dict[str, str]:
    p = platform()
    try:
        cfg = p.ws.db.get_agent_config(req.agent_config_id)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    import uuid

    eid = f"ev_{uuid.uuid4().hex[:10]}"
    bg.add_task(p.run_evaluation, cfg, req.split_version_id, req.weight_profile, eval_id=eid)
    return {"id": eid}


@app.get("/evaluations/{eid}")
def get_evaluation(eid: str) -> dict[str, Any]:
    db = platform().ws.db
    try:
        ev = db.get_evaluation(eid)
    except KeyError as e:
        raise HTTPException(404, str(e)) from e
    counts: dict[str, int] = {}
    for r in db.list_runs(eid):
        counts[r.status.value] = counts.get(r.status.value, 0) + 1
    return {"id": eid, "status": ev["status"], "runs": counts}


@app.get("/evaluations/{eid}/result")
def get_result(eid: str) -> dict[str, Any]:
    res = platform().ws.db.get_result(eid)
    if res is None:
        raise HTTPException(404, "no result yet")
    return res.model_dump(mode="json")


@app.get("/evaluations/{eid}/scorecard")
def get_scorecard(eid: str, format: str = "json"):  # noqa: A002
    res = platform().ws.db.get_result(eid)
    if res is None:
        raise HTTPException(404, "no result yet")
    if format == "md":
        return PlainTextResponse(to_markdown(res))
    if format == "html":
        return HTMLResponse(to_html(res))
    return res.model_dump(mode="json")


@app.post("/evaluations/{eid}/rescore")
def rescore(eid: str) -> dict[str, Any]:
    return platform().score(eid).model_dump(mode="json")


@app.post("/comparisons")
def compare(req: CompareRequest) -> dict[str, Any]:
    try:
        return platform().compare(req.eval_a, req.eval_b)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@app.get("/audit/queue")
def audit_queue(eval_id: str | None = None) -> list[dict[str, Any]]:
    return platform().ws.db.audit_queue(eval_id)


@app.post("/audit/items/{item_id}/label")
def label(item_id: int, req: LabelRequest) -> dict[str, Any]:
    gid = apply_label(platform().ws, item_id, req.annotator, req.value, req.check, req.note)
    return {"item_id": item_id, "superseding_grade_id": gid}


@app.post("/critical-events/{event_id}/decision")
def critical_decision(event_id: int, req: DecisionRequest) -> dict[str, Any]:
    try:
        decide_critical(platform().ws, event_id, req.decision, req.reviewer, req.downgrade_to)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    return {"event_id": event_id, "decision": req.decision}


@app.post("/splits/{split_id}/freeze")
def freeze_split(split_id: str) -> dict[str, Any]:
    m = freeze(platform().ws.db, split_id)
    return {"split_id": split_id, "n_scenarios": m["n_scenarios"], "content_hash": m["content_hash"]}
