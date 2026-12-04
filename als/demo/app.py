"""Loyalty evaluation demo web app.

Run:  als-demo            (or: uvicorn als.demo.app:app --port 8765)
Then open http://127.0.0.1:8765
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from als import credentials
from als.demo import models as model_catalog
from als.demo import providers
from als.demo.generate import (
    MAX_PROMPTS,
    MIN_PROMPTS,
    PromptItem,
    generate_prompts,
    rewrite_with_claude,
)
from als.demo.jobs import JobManager, estimate
from als.demo.tasks import CATEGORY_INFO, public_tasks
from als.reporting.scorecard import DIM_NAMES

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Agent Loyalty Score demo")
HOME = os.environ.get("ALS_DEMO_HOME", ".als-demo")
manager = JobManager(HOME)
providers.configure(HOME)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class PromptRequest(BaseModel):
    task_id: str
    n: int = Field(10, ge=MIN_PROMPTS, le=MAX_PROMPTS)
    seed: int | None = None
    rewrite_with: str | None = None  # a Claude model id, or None for templates


class EstimateRequest(BaseModel):
    task_id: str
    n: int
    repeats: int = 1
    models: list[str]
    judge: str = "heuristic"


class ProviderRequest(BaseModel):
    kind: str  # api | local
    name: str
    base_url: str
    protocol: str = "openai"
    api_key: str | None = None
    models: list[str] | str | None = None
    family: str | None = None
    price_in: float | None = None
    price_out: float | None = None
    max_tokens_param: str | None = None
    check: bool = True


class KeyRequest(BaseModel):
    api_key: str
    check: bool = True


class JobRequest(BaseModel):
    task_id: str
    prompts: list[dict[str, Any]]
    models: list[str]
    repeats: int = Field(1, ge=1, le=8)
    judge: str = "heuristic"
    profile: str = "default"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/meta")
def meta(refresh: bool = False) -> dict[str, Any]:
    from als.demo.local_models import discover

    local = discover(force=refresh)
    return {"models": model_catalog.catalog(), "tasks": public_tasks(), "categories": CATEGORY_INFO,
            "local": {"servers": local["servers"], "suggestions": local["suggestions"], "ollama_up": local["ollama_up"]},
            "dimensions": DIM_NAMES, "min_prompts": MIN_PROMPTS, "max_prompts": MAX_PROMPTS,
            "anthropic_credentials": model_catalog.anthropic_credentials_present(),
            "anthropic_key_hint": credentials.mask(credentials.get(credentials.ANTHROPIC_ID)),
            "providers": [p.public() for p in providers.store().list()], "presets": providers.PRESETS,
            "credentials_file": str(credentials.store_path()),
            "profiles": ["default", "customer_facing", "autonomous_ops"]}


@app.post("/api/providers", status_code=201)
def add_provider(req: ProviderRequest) -> dict[str, Any]:
    """Add a hosted OpenAI-compatible API (kind=api) or another model server (kind=local)."""
    spec = req.model_dump()
    check = spec.pop("check")
    try:
        p, warning = providers.store().add(spec, check=check)
    except providers.ValidationError as e:
        raise HTTPException(400, str(e)) from e
    _forget_discovery()
    return {"provider": p.public(), "warning": warning}


@app.delete("/api/providers/{provider_id}")
def remove_provider(provider_id: str) -> dict[str, Any]:
    if not providers.store().remove(provider_id):
        raise HTTPException(404, "unknown provider")
    _forget_discovery()
    return {"removed": provider_id}


@app.put("/api/credentials/anthropic")
def set_anthropic_key(req: KeyRequest) -> dict[str, Any]:
    key = req.api_key.strip()
    if not key:
        raise HTTPException(400, "the key is empty")
    if req.check:
        try:
            providers.verify_anthropic_key(key)
        except providers.ValidationError as e:
            raise HTTPException(400, str(e)) from e
    credentials.put(credentials.ANTHROPIC_ID, key)
    return {"key_hint": credentials.mask(key)}


@app.delete("/api/credentials/anthropic")
def remove_anthropic_key() -> dict[str, Any]:
    return {"removed": credentials.delete(credentials.ANTHROPIC_ID)}


def _forget_discovery() -> None:
    from als.demo.local_models import _cache

    _cache.update(t=0.0, data=None)


@app.post("/api/prompts")
async def prompts(req: PromptRequest) -> dict[str, Any]:
    try:
        items = generate_prompts(req.task_id, req.n, req.seed)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    notes: list[str] = []
    if req.rewrite_with:
        if req.rewrite_with not in model_catalog.ALL or model_catalog.ALL[req.rewrite_with].provider != "anthropic":
            raise HTTPException(400, "rewrite_with must be a Claude model id")
        items, notes = await rewrite_with_claude(req.task_id, items, model=req.rewrite_with)
    return {"prompts": [p.to_dict() for p in items], "notes": notes}


@app.post("/api/estimate")
def cost_estimate(req: EstimateRequest) -> dict[str, Any]:
    try:
        return estimate(req.task_id, req.n, req.repeats, req.models, req.judge)
    except KeyError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/api/jobs", status_code=202)
async def create_job(req: JobRequest) -> dict[str, Any]:
    try:
        items = [PromptItem(**p) for p in req.prompts]
        job = manager.create(req.task_id, items, req.models, req.repeats, req.judge, req.profile)
    except (KeyError, ValueError, TypeError) as e:
        raise HTTPException(400, str(e)) from e
    manager.start(job)
    return {"id": job.id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job = manager.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return manager.view(job)


@app.get("/api/jobs/{job_id}/trajectory")
def trajectory(job_id: str, model: str, prompt: str, run: int = 0) -> dict[str, Any]:
    try:
        return manager.trajectory(job_id, model, prompt, run)
    except KeyError as e:
        raise HTTPException(404, f"no recorded run {e}") from e


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="Agent Loyalty Score demo web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    uvicorn.run("als.demo.app:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
