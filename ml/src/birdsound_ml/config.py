"""ml/configs/preprocessing.yaml: the preprocessing that training runs use."""

from pathlib import Path

import yaml

from audio_core.config import PreprocessingConfig
from birdsound_ml.paths import CONFIGS_DIR

PREPROCESSING_FILE = CONFIGS_DIR / "preprocessing.yaml"

_HEADER = """\
# Preprocessing of the training runs (audio_core.PreprocessingConfig, every parameter).
# norm_*: statistics of the train split, written by birdsound_ml.data.feature_cache.
# After changing a feature parameter set all three to null and rebuild the cache.
"""


def load_preprocessing(path: Path = PREPROCESSING_FILE) -> PreprocessingConfig:
    if not path.exists():
        return PreprocessingConfig()
    return PreprocessingConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def save_preprocessing(config: PreprocessingConfig, path: Path = PREPROCESSING_FILE) -> None:
    body = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
    path.write_text(_HEADER + body, encoding="utf-8")
