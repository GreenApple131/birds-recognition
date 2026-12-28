"""Frequencies of the mel bands, without torch: the pages need them for their axes."""

import math

from audio_core.config import PreprocessingConfig

# The Slaney scale: even steps up to 1 kHz, above it even steps of the logarithm
_LINEAR_STEP_HZ = 200 / 3
_BREAK_HZ = 1000.0
_LOG_STEP = math.log(6.4) / 27


def band_frequencies(config: PreprocessingConfig) -> list[float]:
    """Hz at the middle of every band, the lowest first."""
    low, high = _mel(config.fmin), _mel(config.fmax)
    # n filters are spread over n + 1 steps: the first one peaks a step above ``fmin``
    step = (high - low) / (config.n_mels + 1)
    return [round(_hz(low + (band + 1) * step), 1) for band in range(config.n_mels)]


def _hz(mel: float) -> float:
    corner = _BREAK_HZ / _LINEAR_STEP_HZ
    if mel < corner:
        return mel * _LINEAR_STEP_HZ
    return _BREAK_HZ * math.exp((mel - corner) * _LOG_STEP)


def _mel(hz: float) -> float:
    if hz < _BREAK_HZ:
        return hz / _LINEAR_STEP_HZ
    return _BREAK_HZ / _LINEAR_STEP_HZ + math.log(hz / _BREAK_HZ) / _LOG_STEP
