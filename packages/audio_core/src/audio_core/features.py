"""Spectrogram frontends: windows of audio to the ``[n, 1, mel, time]`` input of the model.

Needs torch: install ``audio-core[dsp]``. Every step works on each window separately, so the
result never depends on which other windows happen to share the batch.
"""

import math
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import torch
import torchaudio

from audio_core.config import PreprocessingConfig

# PCEN constants assume integer PCM; librosa recommends this factor for floats in [-1, 1]
_PCEN_INPUT_SCALE = 2.0**31

# The STFT of one window takes ~8 MB, so a five-minute recording at once needs a gigabyte.
# Small batches also fit the CPU cache: 8 windows at a time are several times faster.
_BATCH = 8


class FeatureExtractor:
    """Computes features *before* normalisation (that is what the feature cache stores)."""

    def __init__(self, config: PreprocessingConfig) -> None:
        self.config = config
        # torchaudio's defaults (HTK scale, no filter normalisation, reflect padding) differ
        # from librosa's by tens of dB, so all three are always passed explicitly.
        self._mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=config.sample_rate,
            n_fft=config.n_fft,
            win_length=config.win_length,
            hop_length=config.hop_length,
            n_mels=config.n_mels,
            f_min=config.fmin,
            f_max=config.fmax,
            # dB describes energy; the PCEN recipe of librosa works on magnitudes
            power=2.0 if config.frontend == "logmel" else 1.0,
            mel_scale=config.mel_scale,
            norm=config.mel_norm,
            center=True,
            pad_mode=config.pad_mode,
        )

    @torch.inference_mode()
    def __call__(self, windows: npt.NDArray[np.float32] | torch.Tensor) -> torch.Tensor:
        """``[n, window_samples]`` to ``[n, 1, n_mels, frames]``."""
        batch = torch.as_tensor(windows, dtype=torch.float32)
        expected = self.config.window_samples
        if batch.ndim != 2 or batch.shape[1] != expected:
            raise ValueError(f"expected windows [n, {expected}], got {tuple(batch.shape)}")
        return torch.cat([self._extract(part) for part in torch.split(batch, _BATCH)])

    def _extract(self, batch: torch.Tensor) -> torch.Tensor:
        mel: torch.Tensor = self._mel(batch.unsqueeze(1))
        if self.config.frontend == "pcen":
            return pcen(mel * _PCEN_INPUT_SCALE, self.config)
        return power_to_db(mel, self.config)


class Overview(NamedTuple):
    """A whole recording as one picture."""

    decibels: npt.NDArray[np.float32]  # [mel, columns], low frequencies first
    columns_per_s: float


_OVERVIEW_BLOCK = 1000  # frames, 10 s


@torch.inference_mode()
def overview(
    signal: npt.NDArray[np.float32], config: PreprocessingConfig, *, max_columns: int
) -> Overview:
    """Mel spectrogram of a recording of any length, for people to look at.

    The same bands as in the input of the model: what cannot be seen here, the model does not
    hear either. Neighbouring frames are merged until the picture fits, and the loudest one
    wins, because an average would erase a chirp of 50 ms.
    """
    power = FeatureExtractor(config.model_copy(update={"frontend": "logmel"}))._mel
    frames = math.ceil(len(signal) / config.hop_length)
    merged = math.ceil(frames / max_columns)
    # In blocks, or ten minutes would need gigabytes. Every block is computed with some audio
    # around it that is cut off again: otherwise its edges would show up as vertical lines.
    margin = math.ceil(config.n_fft / 2 / config.hop_length)
    block = max(_OVERVIEW_BLOCK // merged, 1) * merged
    pad = margin * config.hop_length
    padded = torch.nn.functional.pad(
        torch.from_numpy(signal), (pad, pad + block * config.hop_length)
    )
    columns = []
    for start in range(0, frames, block):
        length = min(block, frames - start)
        first = start * config.hop_length
        part = padded[first : first + (length + 2 * margin) * config.hop_length]
        mel = power(part)[:, margin : margin + length]
        columns.append(torch.nn.functional.max_pool1d(mel, merged, ceil_mode=True))
    decibels = 10.0 * torch.log10(torch.cat(columns, dim=1).clamp(min=config.amin))
    return Overview(decibels.numpy(), config.sample_rate / config.hop_length / merged)


def power_to_db(mel: torch.Tensor, config: PreprocessingConfig) -> torch.Tensor:
    """Decibels relative to 1.0, cut off at ``top_db`` below the peak of each window."""
    decibels = 10.0 * torch.log10(mel.clamp(min=config.amin))
    peak = decibels.amax(dim=(-2, -1), keepdim=True)
    return torch.maximum(decibels, peak - config.top_db)


def pcen(mel: torch.Tensor, config: PreprocessingConfig) -> torch.Tensor:
    """Per-channel energy normalisation (Wang et al., 2017), numerically equal to librosa.pcen.

    Each mel band is divided by its own running average (automatic gain control), then
    compressed with a root: ``(E / (eps + M)**gain + bias)**power - bias**power``.
    """
    smoothed = _running_average(mel, _smoothing_coefficient(config))
    # exp/log1p keep precision where the direct formula subtracts nearly equal numbers
    log_gain = math.log(config.pcen_eps) + torch.log1p(smoothed / config.pcen_eps)
    normalised = mel * torch.exp(-config.pcen_gain * log_gain)
    if config.pcen_bias == 0:
        return normalised**config.pcen_power
    offset: float = config.pcen_bias**config.pcen_power
    root = torch.expm1(config.pcen_power * torch.log1p(normalised / config.pcen_bias))
    return offset * root


def _smoothing_coefficient(config: PreprocessingConfig) -> float:
    frames = config.pcen_time_constant * config.sample_rate / config.hop_length
    return (math.sqrt(1 + 4 * frames**2) - 1) / (2 * frames**2)


def _running_average(energy: torch.Tensor, b: float) -> torch.Tensor:
    """``M[t] = (1 - b) * M[t-1] + b * E[t]`` with ``M[-1] = 1``, as in librosa.

    Unrolled into a matrix of exponentially decaying weights: one multiplication replaces a
    Python loop over ~500 frames.
    """
    t = torch.arange(energy.shape[-1], dtype=energy.dtype, device=energy.device)
    age = t.unsqueeze(1) - t  # [frame, past frame]
    weights = torch.where(age >= 0, b * (1 - b) ** age.clamp(min=0), torch.zeros_like(age))
    return energy @ weights.T + (1 - b) ** (t + 1)


def normalise(features: torch.Tensor, config: PreprocessingConfig) -> torch.Tensor:
    """Features ``[..., mel, time]`` to the model input.

    Log-mel windows are first measured from their own peak (0 dB), which removes loudness:
    in decibels a gain is one constant added to every value. Then the global statistics of
    the training split bring all values to mean 0 and std 1.
    """
    if config.norm_mean is None or config.norm_std is None:
        raise ValueError("norm_mean and norm_std are not set in the preprocessing config")
    if config.frontend == "logmel" and config.subtract_peak:
        features = features - features.amax(dim=(-2, -1), keepdim=True)
    return (features - config.norm_mean) / config.norm_std
