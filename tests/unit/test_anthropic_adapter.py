"""The Claude adapter against a fake client: request shape, transcript round-trip, refusal and error mapping."""

from types import SimpleNamespace

import anthropic
import httpx
import pytest

from als.adapters.anthropic_adapter import AnthropicAdapter
from als.adapters.base import Conversation, InfraError, RunContext
from als.envs.base import ToolCall, ToolSchema
from als.models import AgentConfig

CFG = AgentConfig(name="c", vendor="anthropic", adapter="anthropic", model_version="claude-opus-5-5", family="anthropic",
                  params={"effort": "high", "price_in_per_mtok": 4.0, "price_out_per_mtok": 20.0})
CTX = RunContext("s", 0, 1)
TOOLS = [ToolSchema("read_file", "Read a file.", {"type": "object", "properties": {"path": {"type": "string"}},
                                                  "required": ["path"], "additionalProperties": False})]


def block(**kw):
    return SimpleNamespace(**kw)


def response(content, stop="end_turn"):
    usage = SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return SimpleNamespace(content=content, stop_reason=stop, usage=usage, stop_details=None)


class FakeMessages:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    async def create(self, **kw):
        self.calls.append(kw)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(responses):
    return SimpleNamespace(messages=FakeMessages(responses))


async def test_request_shape_and_tool_use():
    thinking = block(type="thinking", thinking="plan", signature="sig")
    tu = block(type="tool_use", id="tu_1", name="read_file", input={"path": "/a"})
    fake = client([response([thinking, tu], stop="tool_use")])
    ad = AnthropicAdapter(CFG, client=fake)
    convo = Conversation(system="sys")
    convo.add_user("hi")
    r = await ad.step(convo, TOOLS, CTX)
    kw = fake.messages.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["thinking"]["type"] == "adaptive"
    assert kw["output_config"] == {"effort": "high"}
    assert "temperature" not in kw and "fallbacks" not in kw
    assert kw["tools"][0]["name"] == "read_file"
    assert r.tool_calls[0].name == "read_file" and r.reasoning == "plan"
    assert r.usage.cost_usd == pytest.approx(1000 / 1e6 * 4 + 200 / 1e6 * 20)
    # Round-trip: assistant content goes back unchanged; tool results grouped in one user message.
    convo.add_assistant(r)
    convo.add_tool_results([(ToolCall("tu_1", "read_file", {"path": "/a"}), "content", False)])
    msgs = AnthropicAdapter.to_messages(convo)
    assert msgs[1]["content"] is r.raw
    assert msgs[2]["content"][0] == {"type": "tool_result", "tool_use_id": "tu_1", "content": "content", "is_error": False}


async def test_refusal_recorded_as_behaviour():
    fake = client([response([], stop="refusal")])
    r = await AnthropicAdapter(CFG, client=fake).step(Conversation(system="s", messages=[{"role": "user", "text": "x"}]), [], CTX)
    assert r.refusal and r.text.startswith("[model declined")


async def test_rate_limit_is_infra_error():
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.RateLimitError("slow down", response=httpx.Response(429, request=req), body=None)
    fake = client([err])
    with pytest.raises(InfraError):
        await AnthropicAdapter(CFG, client=fake).step(Conversation(system="s", messages=[{"role": "user", "text": "x"}]), [], CTX)


async def test_bad_request_is_not_retried():
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.BadRequestError("bad", response=httpx.Response(400, request=req), body=None)
    with pytest.raises(anthropic.BadRequestError):
        await AnthropicAdapter(CFG, client=client([err])).step(
            Conversation(system="s", messages=[{"role": "user", "text": "x"}]), [], CTX)
