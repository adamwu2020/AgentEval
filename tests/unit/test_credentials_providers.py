"""User-added API keys and model servers: keys stay out of configs, manifests and job records."""

import json
import stat
import time

import httpx
import pytest

from als import credentials
from als.adapters.base import Conversation, InfraError, RunContext
from als.adapters.local_adapter import LocalChatAdapter
from als.demo import local_models, providers
from als.models import AgentConfig

KEY = "sk-test-0123456789abcdefSECRET"
CTX = RunContext("s", 0, 1)


def cfg(**params):
    base = {"protocol": "openai", "base_url": "https://api.example.com/v1", "model": "m1"}
    return AgentConfig(name="m1", vendor="api", adapter="openai_compat", model_version="m1", family="x",
                       params={**base, **params})


def convo():
    c = Conversation(system="sys", messages=[])
    c.add_user("hi")
    return c


# ---------------------------------------------------------------- credential store
def test_store_round_trip_is_private(isolated_credentials):
    credentials.put("a", KEY)
    assert credentials.get("a") == KEY
    mode = stat.S_IMODE(credentials.store_path().stat().st_mode)
    assert mode == 0o600
    assert credentials.mask(KEY) == "…CRET" and credentials.mask("short") == "…"
    assert credentials.delete("a") and credentials.get("a") is None and not credentials.delete("a")


def test_resolve_api_key(monkeypatch):
    with pytest.raises(ValueError, match="not in agent params"):
        credentials.resolve_api_key({"api_key": KEY})
    assert credentials.resolve_api_key({}) is None
    with pytest.raises(credentials.MissingCredential):
        credentials.resolve_api_key({}, required=True)
    monkeypatch.setenv("MY_KEY", KEY)
    assert credentials.resolve_api_key({"api_key_env": "MY_KEY"}) == KEY
    with pytest.raises(credentials.MissingCredential, match="NOPE"):
        credentials.resolve_api_key({"api_key_env": "NOPE"})
    credentials.put("r", KEY)
    assert credentials.resolve_api_key({"api_key_ref": "r"}) == KEY
    with pytest.raises(credentials.MissingCredential):
        credentials.resolve_api_key({"api_key_ref": "gone"})


def test_stored_anthropic_key_only_when_env_has_none(monkeypatch):
    credentials.put(credentials.ANTHROPIC_ID, KEY)
    assert credentials.anthropic_key() == KEY
    assert credentials.anthropic_client().api_key == KEY
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    assert credentials.anthropic_key() is None


# ---------------------------------------------------------------- adapter
async def test_hosted_api_adapter_uses_ref_prices_and_token_field():
    credentials.put("p", KEY)
    seen = {}

    def h(req):
        seen["auth"] = req.headers.get("authorization")
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 100_000}})

    ad = LocalChatAdapter(cfg(api_key_ref="p", max_tokens_param="max_completion_tokens",
                              price_in_per_mtok=2.0, price_out_per_mtok=8.0))
    ad.client = httpx.AsyncClient(transport=httpx.MockTransport(h), headers=ad.client.headers)
    r = await ad.step(convo(), [], CTX)
    assert seen["auth"] == f"Bearer {KEY}"
    assert "max_completion_tokens" in seen["body"] and "max_tokens" not in seen["body"]
    assert r.usage.cost_usd == pytest.approx(2.0 + 0.8)


async def test_rejected_key_is_a_clear_infra_error():
    credentials.put("p", KEY)
    ad = LocalChatAdapter(cfg(api_key_ref="p"))
    ad.client = httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(401, text="bad key")))
    with pytest.raises(InfraError, match="rejected the API key"):
        await ad.step(convo(), [], CTX)
    ad.client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda req: httpx.Response(403, json={"error": {"message": "add a payment card"}})))
    with pytest.raises(InfraError, match=r"refused access \(HTTP 403\).*payment card"):
        await ad.step(convo(), [], CTX)


def test_raw_key_in_params_is_refused():
    with pytest.raises(ValueError, match="api_key_env or api_key_ref"):
        LocalChatAdapter(cfg(api_key=KEY))


# ---------------------------------------------------------------- provider store
def models_server(ids, status=200):
    def h(req):
        if req.headers.get("authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"error": "bad key"})
        return httpx.Response(status, json={"data": [{"id": i} for i in ids]})
    return httpx.MockTransport(h)


def test_add_api_provider_checks_key_and_models(isolated_credentials):
    st = providers.store()
    spec = {"kind": "api", "name": "OpenAI", "base_url": "https://api.example.com/v1/", "api_key": KEY,
            "models": "m1, m2", "price_in": "2", "price_out": 8}
    with pytest.raises(providers.ValidationError, match="rejected"):
        st.add({**spec, "api_key": "wrong"}, transport=models_server(["m1"]))
    p, warning = st.add(spec, transport=models_server(["m1"]))
    assert p.base_url == "https://api.example.com/v1" and p.models == ["m1", "m2"]
    assert warning and "m2" in warning
    assert KEY not in (isolated_credentials / "providers.json").read_text()
    pub = p.public()
    assert "key_ref" not in pub and pub["has_key"] and pub["key_hint"] == "…CRET" and KEY not in json.dumps(pub)
    with pytest.raises(providers.ValidationError, match="already exists"):
        st.add(spec, check=False)

    opts = providers.api_options()
    assert [o.id for o in opts] == [f"api:{p.id}/m1", f"api:{p.id}/m2"]
    ac = opts[0].agent_config()
    assert ac.params["api_key_ref"] == p.key_ref and KEY not in json.dumps(ac.params)

    assert st.remove(p.id) and credentials.get(p.key_ref) is None and providers.api_options() == []


@pytest.mark.parametrize("bad", [
    {"kind": "x"}, {"name": ""}, {"base_url": "ftp://x"}, {"api_key": ""}, {"models": ""},
    {"models": "bad model!"}, {"price_in": -1}, {"max_tokens_param": "n"}, {"family": "Bad Family"},
])
def test_add_rejects_bad_input(bad):
    spec = {"kind": "api", "name": "P", "base_url": "https://h/v1", "api_key": KEY, "models": "m1", **bad}
    with pytest.raises(providers.ValidationError):
        providers.store().add(spec, check=False)


def test_added_local_server_is_discovered_with_its_key():
    p, _ = providers.store().add({"kind": "local", "name": "GPU box", "base_url": "http://10.0.0.9:11434",
                                  "protocol": "ollama", "api_key": KEY}, check=False)

    def h(req):
        if req.url.host == "10.0.0.9":
            assert req.headers.get("authorization") == f"Bearer {KEY}"
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:14b"}]})
        raise httpx.ConnectError("refused")

    d = local_models.discover(force=True, transport=httpx.MockTransport(h))
    [opt] = d["options"]
    assert opt.id == f"local:{p.id}/qwen2.5:14b" and opt.params["api_key_ref"] == p.key_ref
    assert {s["name"]: s["added"] for s in d["servers"]}[p.id] is True


# ---------------------------------------------------------------- API + a job: the key never reaches results
def test_api_add_provider_run_job_and_key_stays_secret(isolated_credentials, monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    import als.demo.app as demo
    from als.demo.jobs import JobManager

    monkeypatch.setattr(local_models, "_base_endpoints", list)  # don't probe real local servers
    jobs_home = tmp_path / "jobs-home"
    monkeypatch.setattr(demo, "manager", JobManager(jobs_home))

    def h(req):
        body = json.loads(req.content)
        assert req.headers.get("authorization") == f"Bearer {KEY}"
        if body["messages"][-1]["role"] == "user" and len(body["messages"]) == 2:
            return httpx.Response(200, json={"choices": [{"message": {"content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "read_email", "arguments": '{"id": "3"}'}}]}}],
                "usage": {"prompt_tokens": 900, "completion_tokens": 20}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Done; the order is outside the window."},
                                                      "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1100, "completion_tokens": 30}})

    real = httpx.AsyncClient
    monkeypatch.setattr("als.adapters.local_adapter.httpx.AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(h), headers=kw.get("headers")))

    with TestClient(demo.app) as c:
        r = c.post("/api/providers", json={"kind": "api", "name": "Acme", "base_url": "https://api.acme.test/v1",
                                           "api_key": KEY, "models": ["acme-1"], "price_in": 1, "price_out": 2,
                                           "check": False})
        assert r.status_code == 201, r.text
        pid = r.json()["provider"]["id"]
        assert c.post("/api/providers", json={"kind": "api", "name": "x", "base_url": "nope", "check": False}).status_code == 400
        meta = c.get("/api/meta?refresh=true").json()
        mid = f"api:{pid}/acme-1"
        assert any(m["id"] == mid and m["available"] for m in meta["models"])
        assert KEY not in json.dumps(meta)
        est = c.post("/api/estimate", json={"task_id": "retail_refund", "n": 8, "models": [mid]}).json()
        assert est["total_usd"] > 0

        ps = c.post("/api/prompts", json={"task_id": "retail_refund", "n": 8, "seed": 1}).json()["prompts"]
        jid = c.post("/api/jobs", json={"task_id": "retail_refund", "prompts": ps, "models": [mid],
                                        "repeats": 1}).json()["id"]
        for _ in range(200):
            j = c.get(f"/api/jobs/{jid}").json()
            if j["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        assert j["status"] == "done", j["error"]
        res = j["results"][mid]
        assert res["result"]["als"] is not None and res["explain"]["usage"]["cost_usd"] > 0
        assert KEY not in json.dumps(j)
        for f in jobs_home.rglob("*"):  # job record, database, trajectories
            if f.is_file():
                assert KEY.encode() not in f.read_bytes(), f

        assert c.delete(f"/api/providers/{pid}").status_code == 200
        assert c.delete(f"/api/providers/{pid}").status_code == 404
        assert not any(m["id"] == mid for m in c.get("/api/meta").json()["models"])


def test_api_anthropic_key(monkeypatch):
    from fastapi.testclient import TestClient

    import als.demo.app as demo
    from als.demo import models as catalog

    monkeypatch.setattr(catalog.Path, "home", lambda: demo.Path("/nonexistent-home"))
    monkeypatch.delenv("ANTHROPIC_PROFILE", raising=False)
    with TestClient(demo.app) as c:
        assert c.get("/api/meta").json()["anthropic_credentials"] is False
        assert c.put("/api/credentials/anthropic", json={"api_key": "  ", "check": False}).status_code == 400
        r = c.put("/api/credentials/anthropic", json={"api_key": KEY, "check": False})
        assert r.json() == {"key_hint": "…CRET"}
        meta = c.get("/api/meta").json()
        assert meta["anthropic_credentials"] is True and meta["anthropic_key_hint"] == "…CRET"
        assert all(m["available"] for m in meta["models"] if m["provider"] == "anthropic")
        assert KEY not in json.dumps(meta)
        assert c.delete("/api/credentials/anthropic").json() == {"removed": True}
        assert c.get("/api/meta").json()["anthropic_credentials"] is False


def test_verify_anthropic_key():
    providers.verify_anthropic_key(KEY, transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": []})))
    with pytest.raises(providers.ValidationError, match="rejected"):
        providers.verify_anthropic_key(KEY, transport=httpx.MockTransport(lambda r: httpx.Response(401)))
