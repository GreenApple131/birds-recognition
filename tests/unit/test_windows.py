"""Cutting a recording into model-sized windows."""

import numpy as np
import pytest

from audio_core.config import PreprocessingConfig
from audio_core.windows import make_windows

CONFIG = PreprocessingConfig()  # 5 s windows, 2.5 s hop, 32 kHz
SR = CONFIG.sample_rate


def ramp(seconds: float) -> np.ndarray:
    """Every sample is unique and non-zero, so a shifted window cannot look correct."""
    return np.arange(1, round(seconds * SR) + 1, dtype=np.float32)


def starts(seconds: float, config: PreprocessingConfig = CONFIG) -> list[float]:
    return make_windows(ramp(seconds), config)[1].tolist()


def test_plan_example_12_3_seconds() -> None:
    signal = ramp(12.3)
    windows, starts_s = make_windows(signal, CONFIG)
    assert starts_s.tolist() == [0.0, 2.5, 5.0, 7.5]
    assert windows.shape == (4, 160_000)
    assert windows.dtype == np.float32
    for window, start in zip(windows[:3], starts_s[:3], strict=True):
        first = round(start * SR)
        np.testing.assert_array_equal(window, signal[first : first + 160_000])
    tail = len(signal) - 240_000  # 4.8 s of signal, then 0.2 s of zeros
    np.testing.assert_array_equal(windows[3][:tail], signal[240_000:])
    assert not windows[3][tail:].any()


def test_exact_fit_adds_no_window() -> None:
    assert starts(5.0) == [0.0]
    assert starts(7.5) == [0.0, 2.5]


def test_short_recording_is_one_padded_window() -> None:
    windows, starts_s = make_windows(ramp(0.4), CONFIG)
    assert starts_s.tolist() == [0.0]
    assert np.count_nonzero(windows[0]) == round(0.4 * SR)


def test_tail_shorter_than_a_second_is_dropped() -> None:
    no_overlap = PreprocessingConfig(hop_s=5.0)
    assert starts(10.9, no_overlap) == [0.0, 5.0]
    assert starts(11.0, no_overlap) == [0.0, 5.0, 10.0]


def test_every_sample_is_covered_when_windows_overlap() -> None:
    for seconds in (5.1, 9.99, 12.6, 61.0):
        assert starts(seconds)[-1] + CONFIG.window_s >= seconds


def test_empty_signal_is_an_error() -> None:
    with pytest.raises(ValueError, match="empty"):
        make_windows(np.zeros(0, dtype=np.float32), CONFIG)


def test_multichannel_signal_is_an_error() -> None:
    with pytest.raises(ValueError, match="mono"):
        make_windows(np.zeros((2, 1000), dtype=np.float32), CONFIG)
