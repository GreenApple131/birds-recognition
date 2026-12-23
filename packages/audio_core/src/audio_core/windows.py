"""Cut a decoded recording into the fixed-length windows that the model sees."""

import numpy as np
import numpy.typing as npt

from audio_core.config import PreprocessingConfig


def make_windows(
    signal: npt.NDArray[np.float32], config: PreprocessingConfig
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float64]]:
    """Return ``(windows [n, window_samples], starts_s [n])``.

    Windows start every ``hop_s`` until one of them reaches the end of the signal. That last
    window is padded with zeros. It is dropped if it holds less than ``min_tail_s`` of signal,
    unless it is the only one: a short recording still gives one window.
    """
    if signal.ndim != 1:
        raise ValueError(f"expected a mono signal, got shape {signal.shape}")
    if signal.size == 0:
        raise ValueError("the signal is empty")

    size, hop = config.window_samples, config.hop_samples
    min_tail = round(config.min_tail_s * config.sample_rate)
    starts = [0]
    while starts[-1] + size < signal.size and signal.size - (starts[-1] + hop) >= min_tail:
        starts.append(starts[-1] + hop)

    windows = np.zeros((len(starts), size), dtype=np.float32)
    for window, start in zip(windows, starts, strict=True):
        piece = signal[start : start + size]
        window[: piece.size] = piece
    return windows, np.asarray(starts, dtype=np.float64) / config.sample_rate
