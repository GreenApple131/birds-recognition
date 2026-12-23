"""``config.json`` next to ``model.onnx``: everything needed to use the model correctly.

An ONNX file accepts any ``[n, 1, 128, 501]`` array. Features computed differently, or outputs
read in another order, give no error, only wrong birds. So the package carries its whole
context, and loading checks it.
"""

import json
from importlib.metadata import version
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from audio_core.config import PreprocessingConfig
from audio_core.postprocess import PostprocessConfig

MODEL_FILE = "model.onnx"
CONFIG_FILE = "config.json"


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(pattern=r"^[a-z0-9]+-\d+\.\d+\.\d+$")  # e.g. cnn-0.1.0
    architecture: str = Field(min_length=1)
    labels: list[str] = Field(min_length=1)  # position = model output
    thresholds: dict[str, float]
    preprocessing: PreprocessingConfig
    config_hash: str
    postprocess: PostprocessConfig
    # Logits are divided by it before the sigmoid; 1 = not calibrated (P4-T7)
    temperature: float = Field(default=1.0, gt=0)
    audio_core_version: str

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("labels repeat")
        if set(self.thresholds) != set(self.labels):
            raise ValueError("every label needs exactly one threshold")
        if self.preprocessing.config_hash != self.config_hash:
            raise ValueError("config_hash does not match the preprocessing: training/serving skew")
        installed = version("audio-core")
        if installed.split(".")[0] != self.audio_core_version.split(".")[0]:
            raise ValueError(
                f"made with audio-core {self.audio_core_version}, installed is {installed}"
            )
        return self


def load_model_config(path: Path) -> ModelConfig:
    return ModelConfig.model_validate(json.loads(path.read_text(encoding="utf-8")))
