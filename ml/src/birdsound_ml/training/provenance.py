"""Which code and which data a model was trained on."""

import platform
import subprocess
from importlib.metadata import version
from typing import Any

from birdsound_ml.data.downloader import sha256_file
from birdsound_ml.data.feature_cache import FeatureCache, index_hash
from birdsound_ml.data.manifest import NOISE_MANIFEST, RECORDINGS_MANIFEST
from birdsound_ml.data.split import HASH_FILE
from birdsound_ml.paths import ML_ROOT


def provenance(cache: FeatureCache, device: str) -> dict[str, Any]:
    return {
        "git_sha": _git("rev-parse", "HEAD"),
        # Uncommitted changes: the SHA alone does not describe the code
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "config_hash": cache.config.config_hash,
        "index_hash": index_hash(cache.index),
        "manifests": {p.stem: sha256_file(p) for p in (RECORDINGS_MANIFEST, NOISE_MANIFEST)},
        "test_split_hash": HASH_FILE.read_text(encoding="utf-8").strip(),
        "device": device,
        "platform": platform.platform(),
        "torch": version("torch"),
    }


def _git(*args: str) -> str | None:
    """None outside a git checkout, e.g. in a Kaggle notebook."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=ML_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()
