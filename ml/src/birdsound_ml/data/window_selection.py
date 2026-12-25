"""Weak labels: pick the windows of a recording that most likely contain its species (P2-T6).

A xeno-canto label covers the whole file, the model learns from 5 s windows. Training on
windows of silence labelled "chaffinch" teaches it that background noise is a chaffinch.

Strategies (docs/04-ml-design.md#слабкі-мітки-weak-labels):
    S0  the first windows
    S1  the loudest windows in the bird band
    S1K8  the same, but 8 windows of a recording instead of 4
    S2  the windows that rise most above the recording's own noise floor
    S3  all windows

Selection reads its own log-mel features (``selection_config``), not those of the model:
- a model trained on PCEN then sees the same windows, so an ablation compares only frontends;
- ``top_db`` is off. It clips a window 80 dB below *its own* peak, so a loud rumble at 200 Hz
  would lift the empty bins of the bird band and make a windy window look full of song.
"""

import numpy as np
import numpy.typing as npt
import torchaudio

from audio_core.config import PreprocessingConfig

STRATEGIES = ("S0", "S1", "S1K8", "S2", "S3")

SEARCH_S = 120.0  # S0-S2 look at the first two minutes
FIRST_K = 3  # S0
TOP_K = 4  # S1, S2
MORE_K = 8  # S1K8: a new number needs a new name, the name identifies the cache
BIRD_BAND_HZ = (1_000.0, 10_000.0)
FLOOR_PERCENTILE = 20  # S2: level of a mel band when nobody sings
MARGIN_DB = 6.0  # S2: smaller excursions are fluctuations of the noise


def selection_config(config: PreprocessingConfig) -> PreprocessingConfig:
    """Same windows and mel bands as ``config``, plain dB without the ``top_db`` cut."""
    return config.model_copy(update={"frontend": "logmel", "top_db": 1_000.0})


def selection_parameters() -> dict[str, object]:
    """Everything here that changes which windows are chosen: part of the cache identity."""
    return {
        "search_s": SEARCH_S,
        "first_k": FIRST_K,
        "top_k": TOP_K,
        "bird_band_hz": BIRD_BAND_HZ,
        "floor_percentile": FLOOR_PERCENTILE,
        "margin_db": MARGIN_DB,
    }


def select_windows(
    logmel: npt.NDArray[np.float32],
    starts_s: npt.NDArray[np.float64],
    config: PreprocessingConfig,
    strategy: str = "S1",
) -> npt.NDArray[np.int64]:
    """Indices of the selected windows in chronological order.

    ``logmel`` is ``[n, 1, mel, time]`` of all windows, extracted with ``selection_config``.
    """
    if strategy == "S3":
        return np.arange(len(starts_s))
    early = np.flatnonzero(starts_s + config.window_s <= SEARCH_S)
    if early.size == 0:
        early = np.arange(1)
    if strategy == "S0":
        return early[:FIRST_K]
    band = logmel[early, 0][:, _bird_band(config)]
    if strategy in ("S1", "S1K8"):
        score = band.mean(axis=(1, 2))
    elif strategy == "S2":
        score = _excess_over_floor(band)
    else:
        raise ValueError(f"unknown strategy {strategy!r}, expected one of {STRATEGIES}")
    best = np.argsort(-score, kind="stable")[: MORE_K if strategy == "S1K8" else TOP_K]
    return early[np.sort(best)]


def _excess_over_floor(band: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    floor = np.percentile(band, FLOOR_PERCENTILE, axis=(0, 2), keepdims=True)
    excess: npt.NDArray[np.float32] = np.clip(band - floor - MARGIN_DB, 0, None).mean(axis=(1, 2))
    return excess


def _bird_band(config: PreprocessingConfig) -> npt.NDArray[np.bool_]:
    """Mel bins whose centre lies in the bird band."""
    centres = mel_centres_hz(config)
    inside: npt.NDArray[np.bool_] = (centres >= BIRD_BAND_HZ[0]) & (centres <= BIRD_BAND_HZ[1])
    return inside


def mel_centres_hz(config: PreprocessingConfig) -> npt.NDArray[np.float64]:
    """Peak frequency of each filter, read off the filterbank that audio_core really uses."""
    bank = torchaudio.functional.melscale_fbanks(
        n_freqs=config.n_fft // 2 + 1,
        f_min=config.fmin,
        f_max=config.fmax,
        n_mels=config.n_mels,
        sample_rate=config.sample_rate,
        norm=config.mel_norm,
        mel_scale=config.mel_scale,
    ).numpy()
    freqs = np.linspace(0, config.sample_rate / 2, bank.shape[0])
    centres: npt.NDArray[np.float64] = (bank * freqs[:, None]).sum(axis=0) / bank.sum(axis=0)
    return centres
