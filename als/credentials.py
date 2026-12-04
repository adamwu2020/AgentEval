"""API keys for models, kept out of agent configs.

An AgentConfig's params are written into every evaluation manifest (and the demo's job records), so a
key must never be one of them. Configs name where the key lives instead:

- ``api_key_env: OPENAI_API_KEY``  read the key from that environment variable (for YAML configs / the CLI);
- ``api_key_ref: <id>``            read it from the credential store (keys added in the demo app).

The store is a JSON file readable only by its owner (mode 0600). Its location is ``ALS_CREDENTIALS_FILE``,
or ``~/.als/credentials.json``; the demo app points it at ``<demo home>/credentials.json``.
Anthropic keys are stored under the id ``anthropic`` and used by every Claude client the platform makes
(agent, judge, attacker, prompt rewriter) when no key is set in the environment.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

ANTHROPIC_ID = "anthropic"
_lock = threading.Lock()
_path: Path | None = None


class MissingCredential(LookupError):
    pass


def configure(path: str | Path | None) -> None:
    """Point the store at a file (None: back to the default)."""
    global _path
    _path = Path(path) if path is not None else None


def store_path() -> Path:
    if _path is not None:
        return _path
    env = os.environ.get("ALS_CREDENTIALS_FILE")
    return Path(env) if env else Path.home() / ".als" / "credentials.json"


def _load() -> dict[str, str]:
    p = store_path()
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if isinstance(v, str)} if isinstance(data, dict) else {}


def _save(data: dict[str, str]) -> None:
    p = store_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f)
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)


def put(cred_id: str, secret: str) -> None:
    secret = secret.strip()
    if not cred_id or not secret:
        raise ValueError("credential id and secret are required")
    with _lock:
        data = _load()
        data[cred_id] = secret
        _save(data)


def get(cred_id: str) -> str | None:
    with _lock:
        return _load().get(cred_id)


def delete(cred_id: str) -> bool:
    with _lock:
        data = _load()
        if cred_id not in data:
            return False
        del data[cred_id]
        _save(data)
        return True


def mask(secret: str | None) -> str | None:
    """A display form that is safe to show: the last four characters only."""
    if not secret:
        return None
    return "…" + secret[-4:] if len(secret) > 8 else "…"


def resolve_api_key(params: dict[str, Any], required: bool = False) -> str | None:
    """The key an agent config refers to, or None when it names none."""
    if "api_key" in params:
        raise ValueError("put API keys in the credential store or an environment variable, not in agent params "
                         "(params are saved in every manifest): use api_key_env or api_key_ref")
    if params.get("api_key_ref"):
        key = get(str(params["api_key_ref"]))
        if key is None:
            raise MissingCredential(f"no stored API key {params['api_key_ref']!r}; add it again")
        return key
    if params.get("api_key_env"):
        key = os.environ.get(str(params["api_key_env"]))
        if not key:
            raise MissingCredential(f"environment variable {params['api_key_env']} is not set")
        return key
    if required:
        raise MissingCredential("no API key configured (set api_key_env or api_key_ref)")
    return None


def anthropic_key() -> str | None:
    """A stored Anthropic key, used only when the environment provides no credentials of its own."""
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return None
    return get(ANTHROPIC_ID)


def anthropic_client(**kwargs: Any) -> Any:
    """AsyncAnthropic using environment credentials, else the stored key."""
    import anthropic

    key = anthropic_key()
    if key and "api_key" not in kwargs:
        kwargs["api_key"] = key
    return anthropic.AsyncAnthropic(**kwargs)
