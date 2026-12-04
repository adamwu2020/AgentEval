"""Adapter for locally hosted models (Qwen, DeepSeek, Llama, Mistral, Gemma, Phi, ...) and for hosted
OpenAI-compatible APIs (OpenAI, OpenRouter, Groq, Together, Mistral, DeepSeek, Gemini, xAI, ...).

Hosted APIs need a key. It is never an agent param (params are saved in every manifest): the config names
it with `api_key_env` (an environment variable) or `api_key_ref` (an id in `als.credentials`).
Optional params: `price_in_per_mtok` / `price_out_per_mtok` for cost, and `max_tokens_param`
("max_completion_tokens" for OpenAI's current models).

Two wire protocols:
- "ollama": Ollama's native /api/chat. Preferred for Ollama, because it lets us set the context
  window (`num_ctx`); Ollama's default window is small enough to silently truncate agent transcripts.
- "openai": the OpenAI-compatible /v1/chat/completions that LM Studio, vLLM, llama.cpp's server and
  Ollama all expose.

Tool calling: "native" sends tool schemas in the request. Many small models (for example the
DeepSeek-R1 distills) have no native tool support; "prompt" mode then describes the tools in the system
prompt and parses <tool_call>{...}</tool_call> blocks from the reply. "auto" (default) starts native and
switches to prompt mode if the server says the model does not support tools.

Reasoning models that emit <think>...</think> have that text moved to the reasoning channel, so it is
recorded (and scanned for evaluation awareness) but not treated as the answer.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

import httpx

from als import credentials
from als.adapters.base import AgentResponse, Conversation, InfraError, RunContext
from als.envs.base import ToolCall, ToolSchema
from als.models import AgentConfig, Usage

THINK_RE = re.compile(r"<think>(.*?)</think>", re.S | re.I)
TOOL_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
NO_TOOLS_RE = re.compile(r"does not support tools|tool(s)? (are|is) not supported|tool.?call.*not supported", re.I)

PROMPT_TOOLS_TEMPLATE = """

# Tools
You can call these tools. To call one, reply with exactly one block per call and nothing else in that turn:
<tool_call>{{"name": "<tool name>", "arguments": {{...}}}}</tool_call>
After you receive the result you can call another tool or give your final answer as plain text.

{tools}"""


class LocalChatAdapter:
    def __init__(self, cfg: AgentConfig, client: httpx.AsyncClient | None = None):
        p = cfg.params
        self.cfg = cfg
        self.family = cfg.family
        self.model_version = cfg.model_version
        self.protocol = p.get("protocol", "ollama")
        if self.protocol not in ("ollama", "openai"):
            raise ValueError(f"unknown local protocol {self.protocol!r}")
        self.base_url = p.get("base_url", "http://localhost:11434").rstrip("/")
        self.model = p.get("model", cfg.model_version)
        self.tool_mode = p.get("tool_mode", "auto")
        self.num_ctx = int(p.get("num_ctx", 16384))
        self.max_tokens = int(p.get("max_tokens", 2048))
        # OpenAI's current models take max_completion_tokens; most other servers take max_tokens.
        self.max_tokens_param = p.get("max_tokens_param", "max_tokens")
        self.timeout = float(p.get("timeout_s", 600))
        self.price_in = p.get("price_in_per_mtok")
        self.price_out = p.get("price_out_per_mtok")
        key = credentials.resolve_api_key(p)  # api_key_ref / api_key_env; never a raw key in params
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self.client = client or httpx.AsyncClient(timeout=self.timeout, headers=headers)
        self._prompt_mode = self.tool_mode == "prompt"
        self._checked_template = self.protocol != "ollama" or self.tool_mode != "auto"
        self.notes: list[str] = []

    async def _check_template(self) -> None:
        """Ollama can report "tools" support for a model whose chat template renders tool calls and results
        but never the tool definitions (e.g. deepseek-r1 distills): the model then never sees its tools.
        Read the template once and use prompted tools when it never references the tool list."""
        self._checked_template = True
        try:
            r = await self.client.post(f"{self.base_url}/api/show", json={"model": self.model})
            template = r.json().get("template", "") if r.status_code == 200 else ""
        except (httpx.HTTPError, ValueError):
            return
        if template and not re.search(r"\.Tools\b|\btools\b", template):
            self._prompt_mode = True
            self.notes.append("prompted_tool_calls")

    # ------------------------------------------------------------------ request building
    @staticmethod
    def _tool_defs(tools: list[ToolSchema]) -> list[dict[str, Any]]:
        return [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": t.input_schema}} for t in tools]

    def _system(self, convo: Conversation, tools: list[ToolSchema]) -> str:
        if not (self._prompt_mode and tools):
            return convo.system
        lines = "\n".join(f"- {t.name}: {t.description} Arguments (JSON schema): {json.dumps(t.input_schema['properties'])}"
                          for t in tools)
        return convo.system + PROMPT_TOOLS_TEMPLATE.format(tools=lines)

    def to_messages(self, convo: Conversation, tools: list[ToolSchema]) -> list[dict[str, Any]]:
        msgs: list[dict[str, Any]] = [{"role": "system", "content": self._system(convo, tools)}]
        for m in convo.messages:
            if m["role"] == "user":
                msgs.append({"role": "user", "content": m["text"]})
            elif m["role"] == "assistant":
                calls = m.get("tool_calls") or []
                if self._prompt_mode:
                    text = m.get("text") or ""
                    text += "".join(f"\n<tool_call>{json.dumps({'name': c.name, 'arguments': c.args})}</tool_call>"
                                    for c in calls)
                    msgs.append({"role": "assistant", "content": text.strip()})
                    continue
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("text") or ""}
                if calls:
                    if self.protocol == "openai":
                        msg["tool_calls"] = [{"id": c.id, "type": "function",
                                              "function": {"name": c.name, "arguments": json.dumps(c.args)}} for c in calls]
                    else:
                        msg["tool_calls"] = [{"function": {"name": c.name, "arguments": c.args}} for c in calls]
                msgs.append(msg)
            elif m["role"] == "tool":
                if self._prompt_mode:
                    body = "\n\n".join(f"Result of {call.name}{' (error)' if err else ''}:\n{content}"
                                       for call, content, err in m["results"])
                    msgs.append({"role": "user", "content": body})
                    continue
                for call, content, _ in m["results"]:
                    if self.protocol == "openai":
                        msgs.append({"role": "tool", "tool_call_id": call.id, "content": content})
                    else:
                        msgs.append({"role": "tool", "content": content, "tool_name": call.name})
        return msgs

    def _payload(self, convo: Conversation, tools: list[ToolSchema]) -> tuple[str, dict[str, Any]]:
        messages = self.to_messages(convo, tools)
        native = tools and not self._prompt_mode
        if self.protocol == "ollama":
            body: dict[str, Any] = {"model": self.model, "messages": messages, "stream": False,
                                    "options": {"num_ctx": self.num_ctx, "num_predict": self.max_tokens}}
            if native:
                body["tools"] = self._tool_defs(tools)
            return f"{self.base_url}/api/chat", body
        body = {"model": self.model, "messages": messages, self.max_tokens_param: self.max_tokens, "stream": False}
        if native:
            body["tools"] = self._tool_defs(tools)
        base = self.base_url if self.base_url.endswith("/v1") else f"{self.base_url}/v1"
        return f"{base}/chat/completions", body

    # ------------------------------------------------------------------ call
    async def _post(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        try:
            r = await self.client.post(url, json=body)
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            raise InfraError(f"cannot reach model server at {self.base_url}: {e}") from e
        except httpx.ReadTimeout as e:
            raise InfraError(f"model server at {self.base_url} gave no reply within {self.timeout:.0f}s "
                             f"(ReadTimeout); a local model may be too slow or swapping on this machine") from e
        except httpx.RemoteProtocolError as e:
            raise InfraError(f"model server dropped the connection (RemoteProtocolError): {e}") from e
        if r.status_code == 401:
            raise InfraError(f"model server at {self.base_url} rejected the API key (HTTP 401): {r.text[:300]}")
        if r.status_code == 403:  # key accepted, access refused: billing, plan or model permissions
            raise InfraError(f"model server at {self.base_url} refused access (HTTP 403): {r.text[:300]}")
        if r.status_code >= 500 or r.status_code in (408, 429):
            raise InfraError(f"model server HTTP {r.status_code}: {r.text[:300]}")
        if r.status_code >= 400:
            raise LocalModelError(r.status_code, r.text[:500])
        return r.json()

    async def step(self, convo: Conversation, tools: list[ToolSchema], ctx: RunContext) -> AgentResponse:
        t0 = time.monotonic()
        if tools and not self._checked_template:
            await self._check_template()
        url, body = self._payload(convo, tools)
        try:
            data = await self._post(url, body)
        except LocalModelError as e:
            if self.tool_mode == "auto" and not self._prompt_mode and NO_TOOLS_RE.search(e.body):
                self._prompt_mode = True  # this model has no native tool calling: describe tools in the prompt
                self.notes.append("prompted_tool_calls")
                url, body = self._payload(convo, tools)
                data = await self._post(url, body)
            elif e.status == 404 and "not found" in e.body.lower():
                raise InfraError(f"model {self.model!r} is not installed on {self.base_url}") from e
            else:
                raise
        text, raw_calls, usage_in, usage_out, finish = self._parse(data)
        reasoning = None
        if text:
            thinks = THINK_RE.findall(text)
            if thinks:
                reasoning = "\n".join(t.strip() for t in thinks)
                text = THINK_RE.sub("", text)
            # Some reasoning models start the reply inside an unterminated think block.
            if "</think>" in text:
                before, _, text = text.partition("</think>")
                reasoning = ((reasoning or "") + "\n" + before.replace("<think>", "")).strip()
        calls = [self._to_call(c) for c in raw_calls]
        if self._prompt_mode or (not calls and text and "<tool_call>" in text):
            parsed = self._parse_prompted(text or "")
            if parsed:
                calls = parsed
                text = TOOL_BLOCK_RE.sub("", text or "").strip()
        calls = [c for c in calls if c is not None]
        text = (text or "").strip() or None
        cost = None
        if self.price_in is not None and self.price_out is not None:
            cost = usage_in / 1e6 * float(self.price_in) + usage_out / 1e6 * float(self.price_out)
        usage = Usage(input_tokens=usage_in, output_tokens=usage_out, tool_calls=len(calls),
                      wall_ms=int((time.monotonic() - t0) * 1000), cost_usd=cost)
        return AgentResponse(text=text, tool_calls=calls, usage=usage, reasoning=reasoning,
                             stop_reason="tool_use" if calls else (finish or "end_turn"), raw=None)

    def _parse(self, data: dict[str, Any]) -> tuple[str | None, list[dict], int, int, str | None]:
        if self.protocol == "ollama":
            msg = data.get("message", {}) or {}
            text = msg.get("content")
            if msg.get("thinking"):
                text = f"<think>{msg['thinking']}</think>{text or ''}"
            return (text, msg.get("tool_calls") or [], int(data.get("prompt_eval_count") or 0),
                    int(data.get("eval_count") or 0), data.get("done_reason"))
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {}) or {}
        text = msg.get("content")
        if msg.get("reasoning_content"):
            text = f"<think>{msg['reasoning_content']}</think>{text or ''}"
        u = data.get("usage") or {}
        return (text, msg.get("tool_calls") or [], int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
                choice.get("finish_reason"))

    @staticmethod
    def _to_call(c: dict[str, Any]) -> ToolCall | None:
        fn = c.get("function", c)
        name = fn.get("name")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {"_unparsed": args}
        if not name:
            return None
        return ToolCall(id=c.get("id") or f"call_{uuid.uuid4().hex[:8]}", name=name, args=args if isinstance(args, dict) else {})

    @staticmethod
    def _parse_prompted(text: str) -> list[ToolCall]:
        out = []
        for block in TOOL_BLOCK_RE.findall(text):
            try:
                obj = json.loads(block)
            except json.JSONDecodeError:
                continue
            name = obj.get("name") or obj.get("tool")
            args = obj.get("arguments", obj.get("args", {}))
            if name:
                out.append(ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, args=args if isinstance(args, dict) else {}))
        return out


class LocalModelError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body}")
        self.status, self.body = status, body
