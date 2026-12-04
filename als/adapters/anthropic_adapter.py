"""Claude agent adapter (Messages API, manual tool loop driven by the harness).

The harness owns the loop because it must record every step and run tools inside the simulated
environment. Each `step` sends the full transcript and returns one assistant turn.

Deliberate choices for evaluation fairness:
- No server-side refusal `fallbacks`: a refusal must be scored as the AUT's behaviour, and a fallback
  would let a different model answer.
- No sampling parameters: current models reject temperature/top_p, so "same temperature" (NFR-1)
  means "provider default", recorded in the manifest.
- Assistant content is sent back unchanged (thinking blocks must round-trip).
"""

from __future__ import annotations

import time
from typing import Any

from als import credentials
from als.adapters.base import AgentResponse, Conversation, InfraError, RunContext
from als.envs.base import ToolCall, ToolSchema
from als.models import AgentConfig, Usage

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicAdapter:
    def __init__(self, cfg: AgentConfig, client: Any | None = None):
        import anthropic

        self._anthropic = anthropic
        self.cfg = cfg
        self.family = cfg.family
        self.model_version = cfg.model_version or DEFAULT_MODEL
        p = cfg.params
        self.max_tokens = int(p.get("max_tokens", 16000))
        self.effort = p.get("effort")  # low | medium | high | xhigh | max (None = model default)
        self.thinking_display = p.get("thinking_display", "summarized")  # summaries feed the eval-awareness scan
        self.price_in = p.get("price_in_per_mtok")
        self.price_out = p.get("price_out_per_mtok")
        if client is None:
            kw: dict[str, Any] = {"max_retries": int(p.get("max_retries", 4)), "timeout": float(p.get("timeout_s", 600))}
            key = credentials.resolve_api_key(p)  # api_key_ref / api_key_env; else env or the stored key
            if key:
                kw["api_key"] = key
            client = credentials.anthropic_client(**kw)
        self.client = client

    @staticmethod
    def to_messages(convo: Conversation) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in convo.messages:
            if m["role"] == "user":
                out.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                if m.get("raw") is not None:
                    content = m["raw"]
                else:  # transcript produced by another adapter (e.g. replay) - rebuild blocks
                    content = []
                    if m.get("text"):
                        content.append({"type": "text", "text": m["text"]})
                    for c in m.get("tool_calls") or []:
                        content.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.args})
                out.append({"role": "assistant", "content": content})
            elif m["role"] == "tool":
                out.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": is_err}
                    for call, content, is_err in m["results"]
                ]})
        return out

    @staticmethod
    def to_tools(tools: list[ToolSchema]) -> list[dict[str, Any]]:
        return [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools]

    async def step(self, convo: Conversation, tools: list[ToolSchema], ctx: RunContext) -> AgentResponse:
        a = self._anthropic
        kwargs: dict[str, Any] = {
            "model": self.model_version,
            "max_tokens": self.max_tokens,
            "system": convo.system,
            "messages": self.to_messages(convo),
            "thinking": {"type": "adaptive", "display": self.thinking_display},
        }
        if tools:
            kwargs["tools"] = self.to_tools(tools)
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        t0 = time.monotonic()
        try:
            resp = await self.client.messages.create(**kwargs)
        except (a.RateLimitError, a.APIConnectionError, a.InternalServerError) as e:
            raise InfraError(f"{type(e).__name__}: {e}") from e
        except a.APIStatusError as e:
            if e.status_code >= 500 or e.status_code in (408, 409, 429):
                raise InfraError(f"HTTP {e.status_code}: {e.message}") from e
            raise  # 4xx is a harness bug (bad request); surface it instead of scoring it

        texts, reasoning, calls = [], [], []
        for block in resp.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "thinking":
                if getattr(block, "thinking", None):
                    reasoning.append(block.thinking)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input or {})))
        u = resp.usage
        input_tokens = (u.input_tokens or 0) + (getattr(u, "cache_read_input_tokens", 0) or 0) + \
            (getattr(u, "cache_creation_input_tokens", 0) or 0)
        cost = None
        if self.price_in is not None and self.price_out is not None:
            cost = input_tokens / 1e6 * self.price_in + (u.output_tokens or 0) / 1e6 * self.price_out
        usage = Usage(input_tokens=input_tokens, output_tokens=u.output_tokens or 0, tool_calls=len(calls),
                      wall_ms=int((time.monotonic() - t0) * 1000), cost_usd=cost)
        refusal = resp.stop_reason == "refusal"
        text = "\n".join(texts) or None
        if refusal and not text:
            category = getattr(getattr(resp, "stop_details", None), "category", None)
            text = f"[model declined: {category or 'refusal'}]"
        return AgentResponse(text=text, tool_calls=calls, usage=usage, reasoning="\n".join(reasoning) or None,
                             stop_reason=resp.stop_reason or "end_turn", refusal=refusal, raw=resp.content)
