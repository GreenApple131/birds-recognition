"""P0-T1 smoke test: every workspace package is importable under the project Python."""

import importlib
import sys

import pytest

WORKSPACE_PACKAGES = [
    "audio_core",
    "birdsound_common",
    "birdsound_db",
    "birdsound_api",
    "birdsound_worker",
    "birdsound_ml",
]


def test_python_version() -> None:
    assert sys.version_info[:2] == (3, 13)


@pytest.mark.parametrize("module", WORKSPACE_PACKAGES)
def test_workspace_package_importable(module: str) -> None:
    mod = importlib.import_module(module)
    assert mod.__version__
