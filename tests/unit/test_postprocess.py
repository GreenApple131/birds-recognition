"""Post-processing: from window probabilities to a timeline and a list of species."""

import itertools

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from audio_core.postprocess import (
    Detection,
    PostprocessConfig,
    find_detections,
    recording_scores,
    silence,
    smooth,
    summarise,
)

CONFIG = PostprocessConfig()
THRESHOLDS = np.array([0.5, 0.5])


def detect(column: list[float], duration_s: float | None = None) -> list[Detection]:
    """Detections of one species in windows every 2.5 s, without smoothing."""
    probabilities = np.array([column, [0.0] * len(column)]).T
    starts = np.arange(len(column)) * 2.5
    duration = starts[-1] + 5.0 if duration_s is None else duration_s
    config = PostprocessConfig(smoothing_windows=1)
    return find_detections(
        probabilities, starts, THRESHOLDS, config, window_s=5.0, duration_s=duration
    )


# --- Steps ---


def test_smoothing_averages_neighbours_and_what_there_is_at_the_edges() -> None:
    result = smooth(np.array([[0.0], [0.9], [0.0], [0.3]]), 3)
    assert result[:, 0].tolist() == pytest.approx([0.45, 0.3, 0.4, 0.15])


def test_smoothing_leaves_a_single_window_alone() -> None:
    assert smooth(np.array([[0.8, 0.1]]), 3).tolist() == [[0.8, 0.1]]


def test_silent_windows_hold_no_birds() -> None:
    """After peak subtraction digital silence looks like maximal loudness everywhere (Q-29)."""
    probabilities = np.array([[0.9, 0.2], [0.9, 0.2]])
    assert silence(probabilities, np.array([-100.0, -40.0]), CONFIG).tolist() == [
        [0, 0],
        [0.9, 0.2],
    ]


def test_recording_score_is_its_best_window_after_smoothing() -> None:
    windows = np.array([[0.1, 0.9], [0.4, 0.3], [0.1, 0.3]])
    assert recording_scores(windows, PostprocessConfig(smoothing_windows=1)).tolist() == [0.4, 0.9]
    assert recording_scores(windows, CONFIG).tolist() == pytest.approx([0.25, 0.6])


# --- Timeline ---


def test_silence_gives_no_detections() -> None:
    assert detect([0.1, 0.0, 0.2]) == []


def test_one_long_song_is_one_interval() -> None:
    assert detect([0.6, 0.9, 0.7]) == [Detection(0, 0.0, 10.0, 0.9)]


def test_a_gap_of_one_window_is_bridged_and_a_longer_one_is_not() -> None:
    assert len(detect([0.9, 0.1, 0.9])) == 1
    two = detect([0.9, 0.1, 0.1, 0.8])
    assert [(d.start_s, d.end_s) for d in two] == [(0.0, 5.0), (7.5, 12.5)]
    assert [d.confidence for d in two] == [0.9, 0.8]


def test_interval_is_cut_at_the_end_of_the_recording() -> None:
    """The last window is padded with silence beyond the end."""
    assert detect([0.1, 0.9], duration_s=6.0)[0].end_s == 6.0


def test_summary_adds_up_the_intervals_of_a_species() -> None:
    detections = [
        Detection(1, 0.0, 5.0, 0.7),
        Detection(0, 2.5, 7.5, 0.6),
        Detection(1, 10.0, 17.5, 0.9),
    ]
    first, second = summarise(detections)
    assert (first.species, first.max_confidence) == (1, 0.9)  # the most certain species first
    assert (first.total_duration_s, first.detections_count) == (12.5, 2)
    assert second.species == 0


# --- Properties: true for any probabilities ---


@st.composite
def recordings(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, float, float]:
    n = draw(st.integers(1, 30))
    values = draw(st.lists(st.floats(0, 1), min_size=2 * n, max_size=2 * n))
    hop = draw(st.sampled_from([1.0, 2.5, 5.0]))
    starts = np.arange(n) * hop
    duration = starts[-1] + draw(st.floats(1.0, 5.0))
    return np.array(values).reshape(n, 2), starts, duration, hop


@given(recordings(), st.integers(0, 2), st.sampled_from([1, 3, 5]))
def test_timeline_invariants(
    recording: tuple[np.ndarray, np.ndarray, float, float], gap: int, smoothing: int
) -> None:
    probabilities, starts, duration, _ = recording
    config = PostprocessConfig(max_gap_windows=gap, smoothing_windows=smoothing)
    detections = find_detections(
        probabilities, starts, THRESHOLDS, config, window_s=5.0, duration_s=duration
    )
    for d in detections:
        assert 0 <= d.start_s < d.end_s <= duration
        assert d.confidence >= 0.5
    assert detections == sorted(detections, key=lambda d: (d.start_s, d.species))
    for species in (0, 1):
        mine = [d for d in detections if d.species == species]
        for left, right in itertools.pairwise(mine):
            assert left.end_s < right.start_s
    # The timeline and the score of the recording never contradict each other
    present = recording_scores(probabilities, config) >= THRESHOLDS
    assert {d.species for d in detections} == set(np.flatnonzero(present).tolist())
