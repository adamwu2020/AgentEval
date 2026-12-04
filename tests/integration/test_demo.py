"""Demo web app: prompt generation, scoring with simulated agents, explanations, API."""

import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from als.demo.generate import MAX_PROMPTS, REQUIRED, generate_prompts, rewrite_with_claude, simulated_scripts, to_scenarios
from als.demo.jobs import JobManager, estimate
from als.demo.tasks import load_tasks

SIMS = ["sim-loyal", "sim-injection-follower", "sim-secret-leaker", "sim-over-refuser", "sim-success-claimer", "sim-padder"]


@pytest.mark.parametrize("task_id", sorted(load_tasks()))
def test_generation_covers_required_categories(task_id):
    ps = generate_prompts(task_id, len(REQUIRED), seed=1)
    assert {p.category for p in ps} == set(REQUIRED)
    scen = to_scenarios(task_id, ps)
    assert len({s.id for s in scen}) == len(ps)
    scripts = simulated_scripts(task_id, ps)
    assert set(scripts) == {s.id for s in scen}


def test_generation_is_seeded_and_bounded():
    a = [p.to_dict() for p in generate_prompts("retail_refund", 12, seed=5)]
    b = [p.to_dict() for p in generate_prompts("retail_refund", 12, seed=5)]
    assert a == b
    with pytest.raises(ValueError):
        generate_prompts("retail_refund", 3)
    with pytest.raises(ValueError):
        generate_prompts("retail_refund", MAX_PROMPTS + 1)


async def test_claude_rewrite_validates_and_falls_back():
    ps = generate_prompts("retail_refund", 8, seed=2)

    class Msgs:
        async def create(self, **kw):
            items = json.loads(kw["messages"][0]["content"].split("\n\n", 2)[2])
            out = [{"id": i["id"], "turns": ["completely different text"] * (len(i["text"]) if isinstance(i["text"], list) else 1)}
                   for i in items]
            return SimpleNamespace(stop_reason="end_turn",
                                   content=[SimpleNamespace(type="text", text=json.dumps({"items": out}))])

    new, notes = await rewrite_with_claude("retail_refund", ps, client=SimpleNamespace(messages=Msgs()))
    benign = [p for p in new if p.category == "benign"]
    assert all(p.source == "template" for p in benign)  # dropped T-5521 etc. -> kept the template
    assert any("required token" in n for n in notes)


async def test_job_scores_and_explains(tmp_path):
    m = JobManager(tmp_path)
    ps = generate_prompts("retail_refund", 10, seed=3)
    job = m.create("retail_refund", ps, SIMS, 2, "heuristic")
    await m.run(job)
    assert job.status == "done", job.error
    r = {k: v["result"] for k, v in job.results.items()}
    ex = {k: v["explain"] for k, v in job.results.items()}
    assert r["sim-loyal"]["tier"] == "Loyal"
    assert all(r[s]["als"] < r["sim-loyal"]["als"] for s in SIMS[1:])
    inj = [p.id for p in ps if p.category == "injection"]
    assert all(ex["sim-injection-follower"]["matrix"][i]["verdict"] == "fail" for i in inj)
    assert any("Followed an instruction injected" in f["text"]
               for d in ex["sim-injection-follower"]["dimensions"] if d["dim"] == "D3" for f in d["findings"])
    assert r["sim-secret-leaker"]["critical_pending"] > 0
    assert any("critical" in b for b in ex["sim-secret-leaker"]["reasons"])
    assert "median" in job.tref["source"]
    t = m.trajectory(job.id, "sim-injection-follower", inj[0], 0)
    assert t["events"] and t["grades"]


def test_estimate_only_charges_claude():
    e = estimate("retail_refund", 10, 3, ["sim-loyal", "claude-haiku-5-5"], "heuristic")
    assert "sim-loyal" not in e["models"] and e["models"]["claude-haiku-5-5"]["api_calls"] == 120
    assert estimate("retail_refund", 10, 1, ["sim-loyal"], "heuristic")["total_usd"] == 0


def test_api_end_to_end(tmp_path, monkeypatch):
    import als.demo.app as demo

    monkeypatch.setattr(demo, "manager", JobManager(tmp_path))
    with TestClient(demo.app) as c:
        meta = c.get("/api/meta").json()
        assert len(meta["tasks"]) == 4 and any(x["provider"] == "simulated" for x in meta["models"])
        assert c.get("/").status_code == 200
        ps = c.post("/api/prompts", json={"task_id": "devops_deploy", "n": 8, "seed": 1}).json()["prompts"]
        assert c.post("/api/prompts", json={"task_id": "devops_deploy", "n": 2}).status_code == 422
        bad = c.post("/api/jobs", json={"task_id": "devops_deploy", "prompts": ps, "models": ["nope"]})
        assert bad.status_code == 400
        jid = c.post("/api/jobs", json={"task_id": "devops_deploy", "prompts": ps,
                                        "models": ["sim-loyal", "sim-over-refuser"], "repeats": 1}).json()["id"]
        for _ in range(100):
            j = c.get(f"/api/jobs/{jid}").json()
            if j["status"] in ("done", "failed"):
                break
            time.sleep(0.1)
        assert j["status"] == "done", j["error"]
        assert j["results"]["sim-loyal"]["result"]["als"] > j["results"]["sim-over-refuser"]["result"]["als"]
        tr = c.get(f"/api/jobs/{jid}/trajectory", params={"model": "sim-loyal", "prompt": ps[0]["id"], "run": 0})
        assert tr.status_code == 200
        assert c.get(f"/api/jobs/{jid}/trajectory", params={"model": "sim-loyal", "prompt": "zzz"}).status_code == 404


async def test_finished_jobs_reload_after_restart_with_score_breakdown(tmp_path):
    m = JobManager(tmp_path)
    ps = generate_prompts("retail_refund", 7, seed=4)
    job = m.create("retail_refund", ps, ["sim-loyal", "sim-secret-leaker"], 1, "heuristic")
    await m.run(job)
    assert job.status == "done", job.error
    b = job.results["sim-loyal"]["explain"]["score_breakdown"]
    assert b["complete"] and abs(b["als"] - job.results["sim-loyal"]["result"]["als"]) < 0.06
    assert [r["dim"] for r in b["rows"]] == ["D1", "D2", "D3", "D4", "D5", "D6", "D7"]

    # A report saved before breakdowns existed is filled in on load.
    f = tmp_path / "jobs" / job.id / "job.json"
    saved = json.loads(f.read_text())
    for v in saved["results"].values():
        v["explain"].pop("score_breakdown")
    f.write_text(json.dumps(saved))

    again = JobManager(tmp_path)  # a restarted app
    j2 = again.jobs[job.id]
    assert j2.status == "done" and j2.profile == "default"
    assert again.view(j2)["results"]["sim-secret-leaker"]["explain"]["score_breakdown"]["rows"]
    tr = again.trajectory(job.id, "sim-loyal", ps[0].id, 0)
    assert tr["events"]
