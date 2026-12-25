"""Feature cache: deterministic, tied to its preprocessing, and enough to train from."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor
from audio_core.io import decode
from audio_core.windows import make_windows
from birdsound_ml.data import feature_cache, window_selection
from birdsound_ml.data.feature_cache import (
    CacheMismatchError,
    build_cache,
    ensure_cache,
    index_hash,
    open_cache,
)
from birdsound_ml.data.manifest import COLUMNS, NOISE_COLUMNS, ManifestError
from birdsound_ml.data.species import Species

CONFIG = PreprocessingConfig()
SPECIES = [
    Species(code="parus_major", latin="Parus major", uk="синиця", en="tit"),
    Species(code="corvus_cornix", latin="Corvus cornix", uk="ворона", en="crow"),
]


def row(columns: list[str], path: Path, **values: object) -> dict[str, object]:
    base = dict.fromkeys(columns, None) | {
        "duration_s": 1.0,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "local_path": str(path),
    }
    return base | values


@pytest.fixture
def manifests(make_audio, tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tit = make_audio("tit.wav", freq=4000, seconds=12.3)
    crow = make_audio("crow.wav", freq=1200, seconds=3.0)
    rain = make_audio("rain.wav", freq=300, seconds=10.0)
    # Silent for 30 s, then a rising song: neither "the first windows" nor an upside-down
    # spectrogram can pass for the right result
    late = tmp_path / "late.wav"
    song = "aevalsrc='gt(t,30)*0.3*sin(2*PI*(2000+40*(t-30))*t)':s=32000:d=45"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", song, str(late)], check=True)
    tit_row = row(COLUMNS, tit, source="xc", source_id="XC1", species_code="parus_major")
    crow_row = row(COLUMNS, crow, source="xc", source_id="XC2", species_code="corvus_cornix")
    late_row = row(COLUMNS, late, source="xc", source_id="XC3", species_code="parus_major")
    birds = [
        tit_row
        | {"split": "train", "secondary_species": ["Corvus cornix", "Pica pica", "Parus major"]},
        crow_row | {"split": "val", "secondary_species": []},
        late_row | {"split": "train", "secondary_species": ["Corvus corone"]},
    ]
    noise = [row(NOISE_COLUMNS, rain, source="esc50", source_id="n1", group="g", split="train")]
    return pd.DataFrame(birds), pd.DataFrame(noise)


def build(manifests, root: Path, workers: int = 1, config: PreprocessingConfig = CONFIG):
    return build_cache(
        manifests[0], manifests[1], SPECIES, config, "S1", root=root, workers=workers
    )


@pytest.fixture
def index(manifests, tmp_path: Path) -> pd.DataFrame:
    return build(manifests, tmp_path / "cache").index


def test_index_describes_every_window(index: pd.DataFrame) -> None:
    tit = index[index["source_id"] == "XC1"]
    assert tit["start_s"].tolist() == [0.0, 2.5, 5.0, 7.5]
    assert tit["labels"].map(list).tolist() == [["parus_major"]] * 4
    # Only species that the model knows can be masked
    assert tit["secondary"].map(list).tolist() == [["corvus_cornix"]] * 4
    assert set(index["split"]) == {"train", "val"}


def test_noise_has_no_labels_and_its_windows_do_not_overlap(index: pd.DataFrame) -> None:
    noise = index[index["source_id"] == "n1"]
    assert noise["labels"].map(len).tolist() == [0, 0]
    assert noise["start_s"].tolist() == [0.0, 5.0]


def test_noise_windows_do_not_depend_on_the_hop(manifests, tmp_path: Path) -> None:
    config = PreprocessingConfig(window_s=3.0)  # 3 s windows and a hop of 2.5 s
    index = build(manifests, tmp_path / "c", config=config).index
    assert index[index["source_id"] == "n1"]["start_s"].tolist() == [0.0, 3.0, 6.0, 9.0]


def test_carrion_crow_in_the_background_masks_the_hooded_crow(index: pd.DataFrame) -> None:
    """Their calls are the same to the ear, so "no hooded crow here" would be a false label."""
    assert index[index["source_id"] == "XC3"]["secondary"].map(list).iloc[0] == ["corvus_cornix"]


def test_cached_files_hold_the_features_of_the_selected_windows(manifests, tmp_path: Path) -> None:
    cache = build(manifests, tmp_path / "cache")
    late = cache.index[cache.index["source_id"] == "XC3"]
    assert late["start_s"].min() > 25
    windows, starts = make_windows(decode(Path(manifests[0].loc[2, "local_path"])), CONFIG)
    expected = FeatureExtractor(CONFIG)(windows).numpy()[:, 0].astype(np.float16)
    for file, start in zip(late["file"], late["start_s"], strict=True):
        stored = np.load(cache.path(file))
        assert stored.dtype == np.float16
        np.testing.assert_array_equal(stored, expected[starts.tolist().index(start)])


def test_two_builds_are_identical(manifests, tmp_path: Path) -> None:
    a = build(manifests, tmp_path / "a", workers=1)
    b = build(manifests, tmp_path / "b", workers=2)
    assert index_hash(a.index) == index_hash(b.index)


def test_index_hash_sees_the_content_of_the_features(index: pd.DataFrame) -> None:
    changed = index.copy()
    changed.loc[0, "sha256"] = "0" * 64
    assert index_hash(changed) != index_hash(index)


def reopen(manifests, tmp_path: Path, config: PreprocessingConfig = CONFIG):
    return open_cache(manifests[0], manifests[1], SPECIES, config, "S1", root=tmp_path / "cache")


def test_cache_of_another_config_is_not_picked_up(manifests, index, tmp_path: Path) -> None:
    other = PreprocessingConfig(fmin=50.0)
    with pytest.raises(FileNotFoundError):
        reopen(manifests, tmp_path, other)
    # Even if somebody renames the directory, the hash inside it still decides
    (directory,) = (tmp_path / "cache").iterdir()
    directory.rename(tmp_path / "cache" / f"{other.feature_hash[:16]}-S1")
    with pytest.raises(CacheMismatchError):
        reopen(manifests, tmp_path, other)


def test_cache_is_stale_after_the_split_changes(manifests, index, tmp_path: Path) -> None:
    """Otherwise yesterday's train windows would include today's test recordings."""
    birds, noise = manifests
    moved = birds.assign(split=["test", "val", "train"])
    with pytest.raises(CacheMismatchError):
        reopen((moved, noise), tmp_path)


def test_cache_is_stale_after_the_selection_changes(
    manifests, index, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(window_selection, "TOP_K", 2)
    with pytest.raises(CacheMismatchError):
        reopen(manifests, tmp_path)


def test_cache_stays_valid_when_only_the_normalisation_changes(
    manifests, index, tmp_path: Path
) -> None:
    fitted = CONFIG.with_normalisation(mean=-40.0, std=15.0)
    assert len(reopen(manifests, tmp_path, fitted).index) == len(index)


def test_cache_carries_statistics_of_its_own_train_windows(
    manifests, index, tmp_path: Path
) -> None:
    cache = reopen(manifests, tmp_path)
    train = index[index["split"] == "train"]
    pixels = np.stack([np.load(cache.path(f)) for f in train["file"]]).astype(np.float64)
    below_peak = pixels - pixels.max(axis=(1, 2), keepdims=True)
    assert cache.config.norm_mean == pytest.approx(below_peak.mean(), abs=1e-3)
    assert cache.config.norm_std == pytest.approx(below_peak.std(), abs=1e-3)

    # The same cache serves the experiment without peak subtraction, with other statistics
    plain = reopen(manifests, tmp_path, PreprocessingConfig(subtract_peak=False)).config
    assert plain.norm_mean == pytest.approx(pixels.mean(), abs=1e-3)
    assert plain.norm_std == pytest.approx(pixels.std(), abs=1e-3)


def test_changed_or_missing_audio_stops_the_build(manifests, tmp_path: Path) -> None:
    birds, noise = manifests
    crow = Path(birds.loc[1, "local_path"])
    crow.write_bytes(crow.read_bytes() + b"x")
    with pytest.raises(ManifestError, match="XC2"):
        build((birds, noise), tmp_path / "c")
    crow.unlink()
    with pytest.raises(FileNotFoundError):
        build((birds, noise), tmp_path / "c")


def broken(manifests, tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    birds, noise = manifests
    path = tmp_path / "broken.mp3"
    path.write_bytes(b"garbage")
    birds.loc[1, ["local_path", "sha256"]] = [
        str(path),
        hashlib.sha256(b"garbage").hexdigest(),
    ]
    return birds, noise


def test_undecodable_recording_is_skipped_and_reported(
    manifests, tmp_path: Path, caplog, monkeypatch
) -> None:
    monkeypatch.setattr(feature_cache, "MAX_SKIPPED_SHARE", 0.5)
    index = build(broken(manifests, tmp_path), tmp_path / "c").index
    assert "XC2" not in set(index["source_id"])
    assert "XC2" in caplog.text


def test_many_undecodable_recordings_stop_the_build(manifests, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="1 of 4"):
        build(broken(manifests, tmp_path), tmp_path / "c")


def test_missing_cache_is_built_once(manifests, tmp_path: Path, monkeypatch) -> None:
    birds, noise = manifests
    built = ensure_cache(birds, noise, SPECIES, CONFIG, "S1", root=tmp_path, workers=1)
    monkeypatch.setattr(feature_cache, "build_cache", None)  # a second build would fail
    again = ensure_cache(birds, noise, SPECIES, CONFIG, "S1", root=tmp_path, workers=1)
    assert index_hash(again.index) == index_hash(built.index)


def test_stale_cache_is_never_replaced_silently(manifests, index, tmp_path: Path) -> None:
    birds, noise = manifests
    moved = birds.assign(split=["test", "val", "train"])
    with pytest.raises(CacheMismatchError):
        ensure_cache(moved, noise, SPECIES, CONFIG, "S1", root=tmp_path / "cache", workers=1)
