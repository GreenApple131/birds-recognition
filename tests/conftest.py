"""Shared fixtures. Settings in unit tests come from .env.example, never from a developer's .env."""

import subprocess
from collections.abc import Callable, Sequence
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


# --- Audio fixtures: synthesised by ffmpeg on the fly, because audio is never committed ---

AudioFactory = Callable[..., Path]


@pytest.fixture
def make_audio(tmp_path: Path) -> AudioFactory:
    """Write a sine wave to a file; the extension selects container and codec.

    ``make_audio("a.mp3", freq=1000, seconds=2.0, sample_rate=44_100, channels=2)``
    """

    def make(
        name: str,
        *,
        freq: float = 1000.0,
        seconds: float = 2.0,
        sample_rate: int = 44_100,
        channels: int = 1,
        extra: Sequence[str] = (),
    ) -> Path:
        path = tmp_path / name
        source = f"sine=frequency={freq}:sample_rate={sample_rate}:duration={seconds}"
        command = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i", source]
        command += ["-ac", str(channels), *extra, str(path)]
        subprocess.run(command, check=True)
        return path

    return make
