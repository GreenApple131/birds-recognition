"""Shared fixtures. Settings in unit tests come from .env.example, never from a developer's .env."""

from pathlib import Path

import pytest
from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_EXAMPLE = REPO_ROOT / ".env.example"


@pytest.fixture
def env_example(monkeypatch: pytest.MonkeyPatch) -> Path:
    """Path to .env.example, with its variables removed from the process environment.

    Environment variables beat the env file in pydantic-settings, so without the cleanup
    a variable exported in the shell (or by CI) would silently change what a test sees.
    Pass it as ``load_settings(cls, _env_file=env_example)``.
    """
    for name in dotenv_values(ENV_EXAMPLE):
        monkeypatch.delenv(name, raising=False)
    return ENV_EXAMPLE
