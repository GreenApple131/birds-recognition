"""Which windows of a weakly labelled recording are used for training."""

import numpy as np
import pytest

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor
from audio_core.windows import make_windows
from birdsound_ml.data.window_selection import STRATEGIES, select_windows, selection_config

CONFIG = PreprocessingConfig()
SR = CONFIG.sample_rate


def recording(seconds: float, *events: tuple[float, float, float, float]) -> np.ndarray:
    """Quiet noise plus tones given as (start_s, stop_s, freq_hz, amplitude)."""
    t = np.arange(round(seconds * SR)) / SR
    signal = 1e-3 * np.random.default_rng(0).standard_normal(t.size)
    for start, stop, freq, amplitude in events:
        active = (t >= start) & (t < stop)
        signal[active] += amplitude * np.sin(2 * np.pi * freq * t[active])
    return signal.astype(np.float32)


def selected(signal: np.ndarray, strategy: str) -> list[float]:
    windows, starts = make_windows(signal, CONFIG)
    logmel = FeatureExtractor(selection_config(CONFIG))(windows).numpy()
    return starts[select_windows(logmel, starts, CONFIG, strategy)].tolist()


def test_s0_takes_the_first_windows() -> None:
    assert selected(recording(30, (20, 25, 4000, 0.3)), "S0") == [0.0, 2.5, 5.0]


@pytest.mark.parametrize("strategy", ["S1", "S2"])
def test_s1_and_s2_find_the_song_in_a_mostly_silent_recording(strategy: str) -> None:
    starts = selected(recording(60, (40, 50, 4000, 0.1)), strategy)
    assert len(starts) == 4
    assert all(35 < start < 50 for start in starts)


def test_s1_ignores_energy_outside_the_bird_band() -> None:
    signal = recording(60, (0, 15, 300, 0.8), (40, 50, 4000, 0.05))
    assert min(selected(signal, "S1")) > 35


def test_s2_ignores_a_steady_noise_that_attracts_s1() -> None:
    """A loud constant tone (insects, a fan) raises energy, but not above its own floor."""
    signal = recording(60, (0, 50, 5000, 0.2), (54, 56, 3000, 0.02))
    assert min(selected(signal, "S1")) < 45
    best = selected(signal, "S2")
    assert any(start <= 54 and start + 5 >= 56 for start in best)


def test_s1k8_takes_twice_as_many_windows_and_all_of_s1() -> None:
    signal = recording(60, (20, 50, 4000, 0.1))
    more = selected(signal, "S1K8")
    assert len(more) == 8
    assert set(selected(signal, "S1")) < set(more)


def test_s3_takes_everything() -> None:
    assert len(selected(recording(30), "S3")) == 11


@pytest.mark.parametrize("strategy", ["S0", "S1", "S2", "S1K8"])
def test_only_the_first_two_minutes_are_searched(strategy: str) -> None:
    signal = recording(150, (130, 145, 4000, 0.5))
    assert max(selected(signal, strategy)) + CONFIG.window_s <= 120


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_result_is_ordered_unique_and_never_empty(strategy: str) -> None:
    for seconds in (1.0, 6.0, 40.0):
        starts = selected(recording(seconds), strategy)
        assert starts
        assert starts == sorted(set(starts))


def test_selection_does_not_depend_on_the_frontend_under_test() -> None:
    pcen = PreprocessingConfig(frontend="pcen", top_db=60.0)
    assert selection_config(pcen) == selection_config(CONFIG)


def test_unknown_strategy_is_an_error() -> None:
    with pytest.raises(ValueError, match="S9"):
        selected(recording(5), "S9")
