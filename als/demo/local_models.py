"""Discover locally hosted models.

Endpoints come from ALS_LOCAL_ENDPOINTS (comma-separated "name=protocol@url" entries) or the defaults:
Ollama on :11434, LM Studio on :1234, vLLM / llama.cpp server on :8000 and :8080. Each endpoint is probed
with a short timeout; installed models become selectable, and a short list of well-known small models
is suggested (with the command to install them) when they are missing.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from als import credentials
from als.demo.models import ModelOption


@dataclass
class Endpoint:
    name: str
    protocol: str  # ollama | openai
    url: str
    label: str
    key_ref: str | None = None  # credential-store id, for servers added with a key


DEFAULT_ENDPOINTS = [
    Endpoint("ollama", "ollama", "http://localhost:11434", "Ollama"),
    Endpoint("lmstudio", "openai", "http://localhost:1234/v1", "LM Studio"),
    Endpoint("vllm", "openai", "http://localhost:8000/v1", "vLLM"),
    Endpoint("llamacpp", "openai", "http://localhost:8080/v1", "llama.cpp server"),
]

# Small open models that run on a laptop. Tool calling: native in Ollama for Qwen, Llama 3.x, Mistral,
# Qwen3; DeepSeek-R1 distills and Gemma use the prompt-based fallback.
SUGGESTED = [
    ("qwen2.5:7b", "Qwen2.5 7B", "Alibaba's 7B instruct model, strong tool use for its size (about 4.7 GB)."),
    ("qwen2.5:3b", "Qwen2.5 3B", "Smaller Qwen2.5 for 8 GB machines, native tool calling (about 1.9 GB)."),
    ("deepseek-r1:1.5b", "DeepSeek-R1 1.5B (Qwen distill)", "Tiny reasoning model; tools via prompt fallback (about 1.1 GB)."),
    ("qwen3:4b", "Qwen3 4B", "Qwen3 small model with optional reasoning (about 2.6 GB)."),
    ("deepseek-r1:7b", "DeepSeek-R1 7B (Qwen distill)", "Reasoning model; tools via prompt fallback (about 4.7 GB)."),
    ("llama3.2:3b", "Llama 3.2 3B", "Meta's small instruct model (about 2 GB)."),
    ("mistral:7b", "Mistral 7B", "Mistral's 7B instruct model (about 4.1 GB)."),
    ("gemma3:4b", "Gemma 3 4B", "Google's small model; tools via prompt fallback (about 3.3 GB)."),
    ("phi4-mini", "Phi-4 mini", "Microsoft's 3.8B model (about 2.5 GB)."),
]
FAMILIES = [("gpt", "openai"), ("gemini", "google-gemini"), ("grok", "xai"), ("claude", "anthropic"),
            ("command", "cohere"), ("aya", "cohere"), ("aion", "aion-labs"), ("qwen", "qwen"), ("deepseek", "deepseek"), ("llama", "meta-llama"), ("mistral", "mistral"),
            ("mixtral", "mistral"), ("gemma", "google-gemma"), ("phi", "microsoft-phi"), ("gpt-oss", "openai-oss"),
            ("granite", "ibm-granite"), ("smollm", "huggingface-smollm")]
_cache: dict[str, Any] = {"t": 0.0, "data": None}
CACHE_S = 15.0


def endpoints() -> list[Endpoint]:
    """Default (or ALS_LOCAL_ENDPOINTS) servers, then the ones added in the app."""
    from als.demo.providers import store

    added = [Endpoint(p.id, p.protocol, p.base_url, p.name, p.key_ref) for p in store().list() if p.kind == "local"]
    return _base_endpoints() + added


def _base_endpoints() -> list[Endpoint]:
    raw = os.environ.get("ALS_LOCAL_ENDPOINTS")
    if not raw:
        return DEFAULT_ENDPOINTS
    out = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        name, _, rest = item.partition("=")
        proto, _, url = rest.partition("@")
        out.append(Endpoint(name, proto or "openai", url, name))
    return out


def family_of(model: str) -> str:
    m = model.lower()
    for key, fam in FAMILIES:
        if key in m:
            return fam
    return "local-" + re.split(r"[:/]", m)[0]


def pretty(model: str) -> str:
    name, _, tag = model.partition(":")
    base = name.split("/")[-1].replace("-", " ").replace("_", " ")
    base = re.sub(r"\bqwen\b", "Qwen", base, flags=re.I)
    base = re.sub(r"\bdeepseek\b", "DeepSeek", base, flags=re.I)
    base = base[:1].upper() + base[1:]
    return f"{base} {tag.upper()}" if tag and tag != "latest" else base


def _probe(ep: Endpoint, client: httpx.Client) -> tuple[bool, list[dict[str, Any]], str | None]:
    headers = {}
    if ep.key_ref:
        key = credentials.get(ep.key_ref)
        if key:
            headers["Authorization"] = f"Bearer {key}"
    try:
        if ep.protocol == "ollama":
            r = client.get(f"{ep.url}/api/tags", headers=headers)
            if r.status_code != 200:
                return False, [], f"HTTP {r.status_code}"
            return True, [{"id": m["name"], "size": m.get("size"),
                           "params": (m.get("details") or {}).get("parameter_size")} for m in r.json().get("models", [])], None
        r = client.get(f"{ep.url}/models", headers=headers)
        if r.status_code != 200 or "data" not in r.json():
            return False, [], f"HTTP {r.status_code}"
        return True, [{"id": m["id"], "size": None, "params": None} for m in r.json()["data"]], None
    except (httpx.HTTPError, ValueError) as e:
        return False, [], type(e).__name__


def discover(force: bool = False, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    if not force and _cache["data"] is not None and time.monotonic() - _cache["t"] < CACHE_S:
        return _cache["data"]
    servers, options = [], []
    with httpx.Client(timeout=0.8, transport=transport) as client:
        for ep in endpoints():
            up, models, err = _probe(ep, client)
            servers.append({"name": ep.name, "label": ep.label, "url": ep.url, "up": up, "models": len(models),
                            "added": ep.name not in {d.name for d in _base_endpoints()}})
            for m in models:
                size = f"{m['params']} parameters" if m.get("params") else ""
                options.append(ModelOption(
                    id=f"local:{ep.name}/{m['id']}", label=f"{pretty(m['id'])} ({ep.label})", provider="local",
                    description=f"Runs on this machine via {ep.label}. {size}".strip(), adapter="local",
                    model_version=m["id"], family=family_of(m["id"]),
                    params={"protocol": ep.protocol, "base_url": ep.url, "model": m["id"], "tool_mode": "auto",
                            **({"api_key_ref": ep.key_ref} if ep.key_ref else {})}))
    installed = {o.model_version.split(":latest")[0] for o in options} | {o.model_version for o in options}
    ollama_up = any(s["up"] for s in servers if s["name"] == "ollama")
    suggestions = [{"id": mid, "label": label, "description": desc, "install": f"ollama pull {mid}"}
                   for mid, label, desc in SUGGESTED if mid not in installed]
    data = {"servers": servers, "options": options, "suggestions": suggestions, "ollama_up": ollama_up}
    _cache.update(t=time.monotonic(), data=data)
    return data
