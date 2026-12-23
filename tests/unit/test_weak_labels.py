"""Measuring how often a selected window really contains its species."""

import pandas as pd
import pytest

from birdsound_ml.data.weak_labels import (
    Annotation,
    contains_species,
    parse_annotations,
    rating_table,
    sample_windows,
)

SONG = [Annotation("Parus major", 10.0, 12.0), Annotation("Pica pica", 20.0, 21.0)]


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        (8.0, True),  # the whole song is inside
        (11.0, True),  # one second of it is
        (6.0, False),  # ends exactly where the song begins
        (18.0, False),  # another species does not count
    ],
)
def test_window_contains_species_if_a_song_overlaps_it(start: float, expected: bool) -> None:
    assert contains_species(SONG, "Parus major", start, window_s=4.0) is expected


def test_short_call_counts_when_it_is_completely_inside() -> None:
    call = [Annotation("Parus major", 5.0, 5.1)]
    assert contains_species(call, "Parus major", 3.0, window_s=5.0)


def test_a_clipped_edge_of_a_song_does_not_count() -> None:
    assert not contains_species(SONG, "Parus major", 11.9, window_s=5.0)


def test_annotations_are_read_from_the_raw_api_record() -> None:
    raw = {
        "annotations": [
            {"scientific_name": "Parus major", "start_time": 1.5, "end_time": "2.5"},
            {"scientific_name": "Parus major", "start_time": None, "end_time": 3.0},
        ]
    }
    assert parse_annotations(raw) == [Annotation("Parus major", 1.5, 2.5)]
    assert parse_annotations([]) == []


def test_sample_takes_one_window_per_recording_and_strategy() -> None:
    chosen = {f"XC{i}": {"S1": [0.0, 2.5, 5.0], "S2": [5.0, 7.5]} for i in range(30)}
    sample = sample_windows(chosen, 10, seed=1)
    assert sample.groupby("strategy")["source_id"].nunique().to_dict() == {"S1": 10, "S2": 10}
    # Paired: both strategies are judged on the same recordings
    assert set(sample.query("strategy == 'S1'")["source_id"]) == set(
        sample.query("strategy == 'S2'")["source_id"]
    )
    pd.testing.assert_frame_equal(sample, sample_windows(chosen, 10, seed=1))


def test_rating_table_counts_one_rating_for_every_strategy_that_chose_the_window() -> None:
    sample = pd.DataFrame(
        {
            "strategy": ["S1", "S1", "S2", "S2"],
            "source_id": ["XC1", "XC2", "XC1", "XC2"],
            "start_s": [0.0, 5.0, 0.0, 10.0],
        }
    )
    ratings = pd.DataFrame(
        {
            "source_id": ["XC1", "XC2", "XC2"],
            "start_s": [0.0, 5.0, 10.0],
            "rating": ["yes", "no", "unsure"],
        }
    )
    table = rating_table(sample, ratings)
    # "unsure" is left out of the share
    assert table.to_dict("index") == {
        "S1": {"yes": 1, "no": 1, "unsure": 0, "share": 0.5},
        "S2": {"yes": 1, "no": 0, "unsure": 1, "share": 1.0},
    }
