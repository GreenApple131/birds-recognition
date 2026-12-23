"""Every parameter that shapes the model input, in one immutable object with a hash.

The hash is written into the feature cache and next to the trained model. The worker compares
it with its own, so a model never receives features computed with other parameters.
"""

import hashlib
import json
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

_STATISTICS = {"norm_mean", "norm_std", "norm_input_hash"}


class PreprocessingConfig(BaseModel):
    """Defaults are explained in docs/04-ml-design.md, steps D1-D4."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # D1-D2: waveform and windows
    sample_rate: int = Field(default=32_000, gt=0)
    window_s: float = Field(default=5.0, gt=0)
    hop_s: float = Field(default=2.5, gt=0)
    min_tail_s: float = Field(default=1.0, ge=0)

    # D3: mel spectrogram
    n_fft: int = Field(default=2048, gt=0)
    win_length: int = Field(default=2048, gt=0)
    hop_length: int = Field(default=320, gt=0)
    n_mels: int = Field(default=128, gt=0)
    fmin: float = Field(default=150.0, ge=0)
    fmax: float = Field(default=14_000.0, gt=0)
    mel_scale: Literal["slaney", "htk"] = "slaney"
    mel_norm: Literal["slaney"] | None = "slaney"
    pad_mode: Literal["constant", "reflect"] = "constant"

    frontend: Literal["logmel", "pcen"] = "logmel"

    # Frontend "logmel": power to decibels
    amin: float = Field(default=1e-10, gt=0)
    top_db: float = Field(default=80.0, gt=0)
    # Loudness of a window tells which dataset it came from, not which bird sings (risk R17).
    # Applied by normalise(), after the feature cache.
    subtract_peak: bool = True

    # Frontend "pcen" (D4)
    pcen_gain: float = Field(default=0.98, ge=0)
    pcen_bias: float = Field(default=2.0, ge=0)
    pcen_power: float = Field(default=0.5, gt=0)
    pcen_time_constant: float = Field(default=0.4, gt=0)
    pcen_eps: float = Field(default=1e-6, gt=0)

    # Statistics of the training split and the input they were fitted on; None until computed
    norm_mean: float | None = None
    norm_std: float | None = Field(default=None, gt=0)
    norm_input_hash: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.fmin < self.fmax <= self.sample_rate / 2:
            raise ValueError("need fmin < fmax <= sample_rate / 2 (the Nyquist frequency)")
        if self.win_length > self.n_fft:
            raise ValueError("win_length must not exceed n_fft")
        if self.hop_s > self.window_s:
            raise ValueError("hop_s must not exceed window_s: audio in the gaps would be skipped")
        if (self.norm_mean is None) != (self.norm_std is None):
            raise ValueError("norm_mean and norm_std must be set together")
        expected = None if self.norm_mean is None else self._input_hash
        if self.norm_input_hash != expected:
            raise ValueError("the normalisation statistics were fitted on other features")
        return self

    @property
    def window_samples(self) -> int:
        return round(self.window_s * self.sample_rate)

    @property
    def hop_samples(self) -> int:
        return round(self.hop_s * self.sample_rate)

    @property
    def feature_shape(self) -> tuple[int, int, int]:
        """(channel, mel, time) of one window. Centred frames: one per hop plus the one at 0."""
        return (1, self.n_mels, self.window_samples // self.hop_length + 1)

    @property
    def config_hash(self) -> str:
        """Identity of the exact model input, normalisation included."""
        return _sha256(self.model_dump(mode="json"))

    @property
    def feature_hash(self) -> str:
        """Identity of the features before normalisation: the key of the feature cache."""
        return _sha256(self.model_dump(mode="json", exclude=_STATISTICS | {"subtract_peak"}))

    @property
    def _input_hash(self) -> str:
        """Identity of the values that the statistics describe."""
        return _sha256(self.model_dump(mode="json", exclude=_STATISTICS))

    def with_normalisation(self, *, mean: float, std: float) -> Self:
        statistics = {"norm_mean": mean, "norm_std": std, "norm_input_hash": self._input_hash}
        return self.model_validate(self.model_dump() | statistics)


def _sha256(values: dict[str, Any]) -> str:
    canonical = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()
