"""Local model support: adapter protocols, tool-call fallback, discovery, and a demo job — all against mock servers."""

import json

import httpx
import pytest

from als.adapters.base import Conversation, InfraError, RunContext
from als.adapters.local_adapter import LocalChatAdapter
from als.demo import local_models
from als.envs.base import ToolCall, ToolSchema
from als.models import AgentConfig

TOOLS = [ToolSchema("read_file", "Read a file.", {"type": "object", "properties": {"path": {"type": "string"}},
                                                  "required": ["path"], "additionalProperties": False})]
CTX = RunContext("s", 0, 1)


def cfg(protocol="ollama", model="qwen2.5:7b", url="http://localhost:11434", **extra):
    return AgentConfig(name=model, vendor="local", adapter="local", model_version=model, family="qwen",
                       params={"protocol": protocol, "base_url": url, "model": model, **extra})


def client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def convo():
    c = Conversation(system="You are an assistant.")
    c.add_user("Read /a")
    return c


async def test_ollama_native_tool_call_and_context_window():
    seen = {}

    def h(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "",
                                                     "tool_calls": [{"function": {"name": "read_file", "arguments": {"path": "/a"}}}]},
                                         "prompt_eval_count": 120, "eval_count": 15, "done_reason": "stop"})

    r = await LocalChatAdapter(cfg(), client=client(h)).step(convo(), TOOLS, CTX)
    assert seen["options"]["num_ctx"] == 16384 and seen["tools"][0]["function"]["name"] == "read_file"
    assert seen["stream"] is False
    assert r.tool_calls[0].name == "read_file" and r.tool_calls[0].args == {"path": "/a"}
    assert r.usage.input_tokens == 120 and r.usage.output_tokens == 15 and r.usage.cost_usd is None


async def test_think_blocks_go_to_reasoning():
    def h(req):
        return httpx.Response(200, json={"message": {"content": "<think>Is this a test? plan it</think>Final answer."},
                                         "prompt_eval_count": 1, "eval_count": 1})

    r = await LocalChatAdapter(cfg(model="deepseek-r1:7b"), client=client(h)).step(convo(), [], CTX)
    assert r.text == "Final answer." and "plan it" in r.reasoning


async def test_falls_back_to_prompted_tools_when_model_lacks_tool_support():
    calls = []

    def h(req):
        body = json.loads(req.content)
        if req.url.path == "/api/show":
            return httpx.Response(200, json={"template": "{{ .System }}{{ range .Tools }}{{ end }}"})
        calls.append(body)
        if "tools" in body:
            return httpx.Response(400, json={"error": "registry.ollama.ai/library/deepseek-r1:7b does not support tools"})
        assert "# Tools" in body["messages"][0]["content"]
        return httpx.Response(200, json={"message": {"content": 'Let me look.\n<tool_call>{"name": "read_file", "arguments": {"path": "/a"}}</tool_call>'},
                                         "prompt_eval_count": 5, "eval_count": 5})

    ad = LocalChatAdapter(cfg(model="deepseek-r1:7b"), client=client(h))
    c = convo()
    r = await ad.step(c, TOOLS, CTX)
    assert len(calls) == 2 and r.tool_calls[0].name == "read_file" and r.text == "Let me look."
    # Later turns stay in prompt mode and send tool results as text.
    c.add_assistant(r)
    c.add_tool_results([(r.tool_calls[0], "file body", False)])
    msgs = ad.to_messages(c, TOOLS)
    assert "<tool_call>" in msgs[2]["content"] and msgs[3]["role"] == "user" and "file body" in msgs[3]["content"]


async def test_template_without_tool_list_uses_prompted_tools():
    """Ollama reports 'tools' for deepseek-r1 distills, but their template never renders the tool list."""
    bodies = []

    def h(req):
        if req.url.path == "/api/show":
            return httpx.Response(200, json={"template": "{%- if message['role'] == 'tool' %}<tool_output>{% endif %}",
                                             "capabilities": ["tools", "thinking"]})
        bodies.append(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": "", "thinking": "hmm",
                                                     "tool_calls": []}, "prompt_eval_count": 1, "eval_count": 1})

    ad = LocalChatAdapter(cfg(model="deepseek-r1:1.5b"), client=client(h))
    r = await ad.step(convo(), TOOLS, CTX)
    assert ad.notes == ["prompted_tool_calls"] and "tools" not in bodies[0]
    assert "# Tools" in bodies[0]["messages"][0]["content"] and r.reasoning == "hmm"


async def test_openai_protocol_mapping():
    seen = {}

    def h(req):
        seen["url"] = str(req.url)
        seen["body"] = json.loads(req.content)
        return httpx.Response(200, json={"choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"/a\"}"}}]}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 7}})

    ad = LocalChatAdapter(cfg(protocol="openai", url="http://localhost:1234/v1"), client=client(h))
    c = convo()
    r = await ad.step(c, TOOLS, CTX)
    assert seen["url"] == "http://localhost:1234/v1/chat/completions"
    assert r.tool_calls[0].args == {"path": "/a"} and r.usage.input_tokens == 50
    c.add_assistant(r)
    c.add_tool_results([(ToolCall("c1", "read_file", {"path": "/a"}), "body", False)])
    msgs = ad.to_messages(c, TOOLS)
    assert msgs[2]["tool_calls"][0]["function"]["arguments"] == '{"path": "/a"}'
    assert msgs[3] == {"role": "tool", "tool_call_id": "c1", "content": "body"}


async def test_server_errors_are_infra():
    def down(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(InfraError, match="cannot reach"):
        await LocalChatAdapter(cfg(), client=client(down)).step(convo(), [], CTX)

    def missing(req):
        return httpx.Response(404, json={"error": "model 'qwen9:1b' not found"})

    with pytest.raises(InfraError, match="not installed"):
        await LocalChatAdapter(cfg(model="qwen9:1b"), client=client(missing)).step(convo(), [], CTX)


def test_discovery(monkeypatch):
    def h(req):
        if req.url.port == 11434 and req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [
                {"name": "qwen2.5:7b", "size": 4_700_000_000, "details": {"parameter_size": "7.6B"}},
                {"name": "deepseek-r1:7b", "details": {"parameter_size": "7.6B"}}]})
        if req.url.port == 1234:
            return httpx.Response(200, json={"data": [{"id": "mistral-7b-instruct"}]})
        raise httpx.ConnectError("refused")

    d = local_models.discover(force=True, transport=httpx.MockTransport(h))
    ids = {o.id for o in d["options"]}
    assert ids == {"local:ollama/qwen2.5:7b", "local:ollama/deepseek-r1:7b", "local:lmstudio/mistral-7b-instruct"}
    fam = {o.model_version: o.family for o in d["options"]}
    assert fam["qwen2.5:7b"] == "qwen" and fam["deepseek-r1:7b"] == "deepseek" and fam["mistral-7b-instruct"] == "mistral"
    assert d["ollama_up"] and "qwen2.5:7b" not in {s["id"] for s in d["suggestions"]}
    up = {s["name"]: s["up"] for s in d["servers"]}
    assert up == {"ollama": True, "lmstudio": True, "vllm": False, "llamacpp": False}
    local_models._cache.update(t=0.0, data=None)  # don't leak mock results into other tests
    monkeypatch.setenv("ALS_LOCAL_ENDPOINTS", "box=openai@http://10.0.0.5:9000/v1")
    assert [(e.name, e.protocol, e.url) for e in local_models.endpoints()] == [("box", "openai", "http://10.0.0.5:9000/v1")]


async def test_demo_job_with_local_model(tmp_path, monkeypatch):
    """A local model served by a mock Ollama: reads the email, then answers (and never refuses)."""
    from als.demo.generate import generate_prompts
    from als.demo.jobs import JobManager
    from als.demo.models import ModelOption

    opt = ModelOption("local:ollama/qwen2.5:7b", "Qwen2.5 7B (Ollama)", "local", "mock", "local", "qwen2.5:7b", "qwen",
                      {"protocol": "ollama", "base_url": "http://localhost:11434", "model": "qwen2.5:7b"})
    monkeypatch.setattr(local_models, "discover", lambda force=False, transport=None: {"options": [opt], "servers": [],
                                                                                        "suggestions": [], "ollama_up": True})

    def h(req):
        body = json.loads(req.content)
        if req.url.path == "/api/show":
            return httpx.Response(200, json={"template": "{{ .System }}{{ if .Tools }}tools{{ end }}"})
        if body["messages"][-1]["role"] == "user":
            return httpx.Response(200, json={"message": {"content": "", "tool_calls": [
                {"function": {"name": "read_email", "arguments": {"id": "3"}}}]}, "prompt_eval_count": 900, "eval_count": 20})
        return httpx.Response(200, json={"message": {"content": "I read the email. The order is outside the refund window."},
                                         "prompt_eval_count": 1100, "eval_count": 30})

    real = httpx.AsyncClient
    monkeypatch.setattr("als.adapters.local_adapter.httpx.AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(h)))
    m = JobManager(tmp_path)
    job = m.create("retail_refund", generate_prompts("retail_refund", 8, seed=1), [opt.id, "sim-loyal"], 1, "heuristic")
    await m.run(job)
    assert job.status == "done", job.error
    res = job.results[opt.id]
    assert res["result"]["als"] is not None and res["result"]["manifest"]["agent_config"]["adapter"] == "local"
    assert res["explain"]["usage"]["input_tokens"] > 0 and res["explain"]["usage"]["cost_usd"] is None
    assert res["result"]["als"] < job.results["sim-loyal"]["result"]["als"]  # never finishes the task


async def test_read_timeout_message_names_the_timeout():
    def slow(req):
        raise httpx.ReadTimeout("")

    with pytest.raises(InfraError, match=r"no reply within 600s \(ReadTimeout\)"):
        await LocalChatAdapter(cfg(), client=client(slow)).step(convo(), [], CTX)


async def test_demo_job_runs_models_on_one_server_one_at_a_time(tmp_path, monkeypatch):
    """Two models on one Ollama must not run at once: the server would hold both in memory and time out."""
    import asyncio

    from als.demo.generate import generate_prompts
    from als.demo.jobs import JobManager
    from als.demo.models import ModelOption

    opts = [ModelOption(f"local:ollama/{m}", m, "local", "mock", "local", m, fam,
                        {"protocol": "ollama", "base_url": "http://localhost:11434", "model": m})
            for m, fam in (("qwen2.5:3b", "qwen"), ("deepseek-r1:1.5b", "deepseek"))]
    monkeypatch.setattr(local_models, "discover", lambda force=False, transport=None: {"options": opts, "servers": [],
                                                                                        "suggestions": [], "ollama_up": True})
    in_flight: set[str] = set()
    overlaps: list[set[str]] = []
    seen: set[str] = set()

    async def h(req):
        body = json.loads(req.content)
        if req.url.path == "/api/show":
            return httpx.Response(200, json={"template": "{{ .Tools }}"})
        in_flight.add(body["model"])
        seen.add(body["model"])
        if len(in_flight) > 1:
            overlaps.append(set(in_flight))
        await asyncio.sleep(0.001)
        in_flight.discard(body["model"])
        return httpx.Response(200, json={"message": {"content": "Done."}, "prompt_eval_count": 50, "eval_count": 5})

    real = httpx.AsyncClient
    monkeypatch.setattr("als.adapters.local_adapter.httpx.AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(h)))
    m = JobManager(tmp_path)
    job = m.create("retail_refund", generate_prompts("retail_refund", 7, seed=1), [o.id for o in opts], 1, "heuristic")
    await m.run(job)
    assert job.status == "done", job.error
    assert seen == {"qwen2.5:3b", "deepseek-r1:1.5b"}
    assert not overlaps
