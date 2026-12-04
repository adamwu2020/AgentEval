"""Keep tests away from real API keys and the user's added providers."""

import os
import tempfile

import pytest


def pytest_configure(config):
    # Set before anything imports als.demo.app, which configures its home at import time.
    home = tempfile.mkdtemp(prefix="als-test-home-")
    os.environ["ALS_DEMO_HOME"] = home
    os.environ["ALS_CREDENTIALS_FILE"] = os.path.join(home, "credentials.json")


@pytest.fixture(autouse=True)
def isolated_credentials(tmp_path, monkeypatch):
    from als import credentials
    from als.demo import local_models, providers

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    home = tmp_path / "demo-home"
    providers.configure(home)
    local_models._cache.update(t=0.0, data=None)
    yield home
    credentials.configure(None)
    providers._store = None
    local_models._cache.update(t=0.0, data=None)
