"""Models and endpoints that users add in the demo app.

Two kinds:
- "api": a hosted OpenAI-compatible API (OpenAI, OpenRouter, Groq, Together, Mistral, DeepSeek, Gemini,
  xAI, or any other) with an API key and the model names to evaluate. Each model becomes an option
  `api:<provider id>/<model>`.
- "local": an extra model server (Ollama or OpenAI-compatible) at any URL, optionally with a key. Its
  installed models are discovered like the default local servers.

Settings are saved in `<demo home>/providers.json`. Keys are not: they go to the credential store
(`als.credentials`, a 0600 file), one per provider, and configs refer to them by id. A key is only ever
sent to the URL it was added with, and the API never returns it (only its last four characters).
"""

from __future__ import annotations

import json
import re
import threading
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

from als import credentials

PRESETS = [
    {"id": "openai", "label": "OpenAI", "base_url": "https://api.openai.com/v1", "max_tokens_param": "max_completion_tokens"},
    {"id": "openrouter", "label": "OpenRouter", "base_url": "https://openrouter.ai/api/v1"},
    {"id": "gemini", "label": "Google Gemini", "base_url": "https://generativelanguage.googleapis.com/v1beta/openai"},
    {"id": "mistral", "label": "Mistral", "base_url": "https://api.mistral.ai/v1"},
    {"id": "deepseek", "label": "DeepSeek", "base_url": "https://api.deepseek.com/v1"},
    {"id": "groq", "label": "Groq", "base_url": "https://api.groq.com/openai/v1"},
    {"id": "together", "label": "Together AI", "base_url": "https://api.together.xyz/v1"},
    {"id": "xai", "label": "xAI", "base_url": "https://api.x.ai/v1"},
    {"id": "cohere", "label": "Cohere", "base_url": "https://api.cohere.ai/compatibility/v1"},
    {"id": "aionlabs", "label": "Aion Labs", "base_url": "https://api.aionlabs.ai/v1"},
    {"id": "custom", "label": "Other OpenAI-compatible API", "base_url": ""},
]
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}$")
_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")


@dataclass
class Provider:
    id: str
    kind: str  # api | local
    name: str
    base_url: str
    protocol: str = "openai"  # openai | ollama (local only)
    models: list[str] = field(default_factory=list)  # api only
    key_ref: str | None = None
    family: str | None = None
    price_in: float | None = None  # USD per million tokens
    price_out: float | None = None
    max_tokens_param: str = "max_tokens"

    def public(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("key_ref")
        d["has_key"] = bool(self.key_ref)
        d["key_hint"] = credentials.mask(credentials.get(self.key_ref)) if self.key_ref else None
        return d


class ValidationError(ValueError):
    pass


def _clean_url(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if not re.match(r"^https?://[^\s/]+", url):
        raise ValidationError("the URL must start with http:// or https://")
    return url


def _num(v: Any, what: str) -> float | None:
    if v in (None, ""):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError) as e:
        raise ValidationError(f"{what} must be a number") from e
    if x < 0:
        raise ValidationError(f"{what} cannot be negative")
    return x


def probe(base_url: str, protocol: str, key: str | None, transport: httpx.BaseTransport | None = None,
          timeout: float = 8.0) -> dict[str, Any]:
    """List the server's models to check the URL and key. Returns {ok, models, warning}; raises on a hard failure."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    url = f"{base_url}/api/tags" if protocol == "ollama" else f"{base_url}/models"
    try:
        with httpx.Client(timeout=timeout, transport=transport, headers=headers) as c:
            r = c.get(url)
    except httpx.HTTPError as e:
        raise ValidationError(f"cannot reach {base_url}: {type(e).__name__}") from e
    if r.status_code == 401:
        raise ValidationError("the server rejected the API key (HTTP 401)")
    if r.status_code == 403:
        raise ValidationError(f"the server refused access with this key (HTTP 403): {_error_text(r)}")
    if r.status_code != 200:
        return {"models": None, "warning": f"could not list models (HTTP {r.status_code}); added without checking"}
    try:
        data = r.json()
        ids = [m["name"] for m in data["models"]] if protocol == "ollama" else [m["id"] for m in data["data"]]
    except (ValueError, KeyError, TypeError):
        return {"models": None, "warning": "the server's model list was not in the expected format"}
    return {"models": ids, "warning": None}


def _error_text(r: httpx.Response) -> str:
    try:
        err = r.json().get("error")
        msg = err.get("message") if isinstance(err, dict) else err
    except (ValueError, AttributeError):
        msg = None
    return str(msg or r.text)[:300]


class ProviderStore:
    def __init__(self, home: str | Path):
        self.path = Path(home) / "providers.json"
        self._lock = threading.Lock()

    def list(self) -> list[Provider]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return []
        return [Provider(**p) for p in raw]

    def get(self, pid: str) -> Provider | None:
        return next((p for p in self.list() if p.id == pid), None)

    def _write(self, items: list[Provider]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([asdict(p) for p in items], indent=1))

    def add(self, spec: dict[str, Any], check: bool = True, transport: httpx.BaseTransport | None = None
            ) -> tuple[Provider, str | None]:
        """Validate, check the server (unless check=False) and save. Returns (provider, warning)."""
        kind = spec.get("kind")
        if kind not in ("api", "local"):
            raise ValidationError("kind must be 'api' or 'local'")
        name = (spec.get("name") or "").strip()
        if not _NAME_RE.match(name):
            raise ValidationError("name: 1–40 letters, digits, spaces, '.', '_' or '-'")
        base_url = _clean_url(spec.get("base_url", ""))
        protocol = spec.get("protocol") or "openai"
        if protocol not in ("openai", "ollama") or (kind == "api" and protocol != "openai"):
            raise ValidationError("protocol must be 'openai' (or 'ollama' for a local server)")
        key = (spec.get("api_key") or "").strip() or None
        if kind == "api" and not key:
            raise ValidationError("an API key is required")
        models: list[str] = []
        if kind == "api":
            raw = spec.get("models") or []
            models = [m.strip() for m in (raw.split(",") if isinstance(raw, str) else raw) if m and m.strip()]
            models = list(dict.fromkeys(models))
            if not models:
                raise ValidationError("list at least one model name")
            bad = [m for m in models if not _MODEL_RE.match(m)]
            if bad:
                raise ValidationError(f"invalid model name: {bad[0]!r}")
        mtp = spec.get("max_tokens_param") or "max_tokens"
        if mtp not in ("max_tokens", "max_completion_tokens"):
            raise ValidationError("max_tokens_param must be max_tokens or max_completion_tokens")
        family = (spec.get("family") or "").strip() or None
        if family and not re.match(r"^[a-z0-9][a-z0-9_-]{0,39}$", family):
            raise ValidationError("family: lowercase letters, digits, '_' or '-'")
        p = Provider(id=f"{re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')[:24]}-{uuid.uuid4().hex[:4]}",
                     kind=kind, name=name, base_url=base_url, protocol=protocol, models=models, family=family,
                     price_in=_num(spec.get("price_in"), "input price"), price_out=_num(spec.get("price_out"), "output price"),
                     max_tokens_param=mtp)
        if any(x.name.lower() == name.lower() for x in self.list()):
            raise ValidationError(f"a provider named {name!r} already exists")
        warning = None
        if check:
            found = probe(base_url, protocol, key, transport=transport)
            warning = found["warning"]
            if kind == "api" and found["models"] is not None:
                missing = [m for m in models if m not in found["models"]]
                if missing:
                    warning = f"the server does not list {', '.join(missing)}; check the model name"
        with self._lock:
            items = self.list()
            if any(x.name.lower() == name.lower() for x in items):
                raise ValidationError(f"a provider named {name!r} already exists")
            if key:
                p.key_ref = f"provider:{p.id}"
                credentials.put(p.key_ref, key)
            items.append(p)
            self._write(items)
        return p, warning

    def remove(self, pid: str) -> bool:
        with self._lock:
            items = self.list()
            p = next((x for x in items if x.id == pid), None)
            if p is None:
                return False
            if p.key_ref:
                credentials.delete(p.key_ref)
            self._write([x for x in items if x.id != pid])
            return True


def verify_anthropic_key(key: str, transport: httpx.BaseTransport | None = None) -> None:
    """Check a key by listing models (free). Raises ValidationError if Anthropic rejects it."""
    try:
        with httpx.Client(timeout=10.0, transport=transport) as c:
            r = c.get("https://api.anthropic.com/v1/models", params={"limit": 1},
                      headers={"x-api-key": key, "anthropic-version": "2023-06-01"})
    except httpx.HTTPError as e:
        raise ValidationError(f"cannot reach the Anthropic API: {type(e).__name__}") from e
    if r.status_code in (401, 403):
        raise ValidationError(f"Anthropic rejected the key (HTTP {r.status_code})")
    if r.status_code >= 400:
        raise ValidationError(f"Anthropic API returned HTTP {r.status_code}")


# ---------------------------------------------------------------- the app's store and the options it adds
_store: ProviderStore | None = None


def configure(home: str | Path) -> ProviderStore:
    """Keep added providers and their keys under the demo home."""
    global _store
    _store = ProviderStore(home)
    credentials.configure(Path(home) / "credentials.json")
    return _store


def store() -> ProviderStore:
    if _store is None:
        import os

        return configure(os.environ.get("ALS_DEMO_HOME", ".als-demo"))
    return _store


def api_options() -> list[Any]:
    """One model option per (hosted API provider, model)."""
    from als.demo.local_models import family_of
    from als.demo.models import ModelOption

    out = []
    for p in store().list():
        if p.kind != "api":
            continue
        for m in p.models:
            params: dict[str, Any] = {"protocol": "openai", "base_url": p.base_url, "model": m, "tool_mode": "auto",
                                      "api_key_ref": p.key_ref, "max_tokens_param": p.max_tokens_param,
                                      "provider_id": p.id}
            if p.price_in is not None and p.price_out is not None:
                params.update(price_in_per_mtok=p.price_in, price_out_per_mtok=p.price_out)
                price = f" ${p.price_in:g} / ${p.price_out:g} per M tokens."
            else:
                price = " No prices set, so cost is not tracked."
            out.append(ModelOption(id=f"api:{p.id}/{m}", label=f"{m} ({p.name})", provider="api",
                                   description=f"Hosted API at {p.base_url}.{price}", adapter="openai_compat",
                                   model_version=m, family=p.family or family_of(m), params=params,
                                   price_in=p.price_in, price_out=p.price_out))
    return out
