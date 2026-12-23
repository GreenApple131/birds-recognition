"""The train/val/test split: no author on both sides, and frozen once made."""

import hashlib

import numpy as np
import pandas as pd
import pytest

from birdsound_ml.data import split as split_module
from birdsound_ml.data.manifest import load_noise, load_recordings
from birdsound_ml.data.split import (
    SplitFrozenError,
    assign_noise,
    assign_recordings,
    author_groups,
    frozen_test_hash,
    leaks,
    write_split,
)


def recordings(species: int = 4, per_species: int = 200, authors: int = 150) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = [
        {
            "source_id": f"XC{s * 1000 + i}",
            "species_code": f"genus_species{chr(97 + s)}",
            "recordist": f"Author {rng.integers(authors)}",
            "sha256": hashlib.sha256(f"{s}-{i}".encode()).hexdigest(),
            "split": None,
        }
        for s in range(species)
        for i in range(per_species)
    ]
    return pd.DataFrame(rows)


def test_no_author_is_shared_between_splits() -> None:
    assert leaks(assign_recordings(recordings()), "recordist") == []


def test_one_author_spelled_in_two_ways_is_one_group() -> None:
    df = recordings()
    df["recordist"] = ["Jan  KOWALSKI", "jan kowalski"] * (len(df) // 2)
    df.loc[200:, "recordist"] = [f"Author {i}" for i in range(len(df) - 200)]
    split = assign_recordings(df)["split"]
    assert split[:200].nunique() == 1


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("Alexander Kürthy", "alexander kurthy"),  # diacritics
        ("Walravens, Eric", "Eric Walravens"),  # order
        ("Olivier SWIFT", "Olivier Swift & Marie Dupont"),  # with a co-author
        ("Olivier Swift, Paul Martin", "Marie Dupont / Olivier SWIFT"),  # shared co-author
    ],
)
def test_variants_of_one_author_are_one_group(a: str, b: str) -> None:
    groups = author_groups(pd.Series([a, "Somebody Else", b]))
    assert groups[0] == groups[2] != groups[1]


def test_different_authors_stay_apart() -> None:
    names = ["Jan Kowalski", "Jan Nowak", "Jan", "Piotr Kowalski", "XC Team"]
    assert author_groups(pd.Series(names)).nunique() == len(names)


def test_proportions_hold_for_every_species() -> None:
    df = assign_recordings(recordings())
    share = pd.crosstab(df["species_code"], df["split"], normalize="index")
    assert share["train"].between(0.65, 0.75).all()
    assert share["val"].between(0.11, 0.19).all()
    assert share["test"].between(0.11, 0.19).all()


def test_same_seed_gives_the_same_split_in_any_row_order() -> None:
    df = recordings()
    shuffled = df.sample(frac=1, random_state=1).reset_index(drop=True)
    a = assign_recordings(df).set_index("source_id")["split"]
    b = assign_recordings(shuffled).set_index("source_id")["split"]
    pd.testing.assert_series_equal(a.sort_index(), b.sort_index())


def test_author_with_over_30_percent_of_a_species_goes_to_train() -> None:
    df = recordings(species=2)
    df.loc[:69, "recordist"] = "Dominant"  # 35 % of the first species
    assert set(assign_recordings(df).query("recordist == 'Dominant'")["split"]) == {"train"}


def test_noise_clips_of_one_original_stay_together() -> None:
    df = pd.DataFrame(
        {
            "source_id": [str(i) for i in range(400)],
            "source": ["esc50"] * 400,
            "category": ["rain", "wind"] * 200,
            "group": [f"g{i // 4}" for i in range(400)],
        }
    )
    assigned = assign_noise(df)
    assert leaks(assigned, "group") == []
    assert assigned["split"].value_counts(normalize=True)["train"] == pytest.approx(0.7, abs=0.03)


def test_hash_covers_the_test_part_only() -> None:
    df = assign_recordings(recordings())
    noise = df.assign(species_code="noise", source_id="n" + df["source_id"])
    base = frozen_test_hash(df, noise)
    in_train, in_test = (df.index[df["split"] == s][0] for s in ("train", "test"))
    changed = df["sha256"].copy()
    changed[in_train] = "0" * 64
    assert frozen_test_hash(df.assign(sha256=changed), noise) == base
    relabelled = df["species_code"].copy()
    relabelled[in_test] = "other_species"
    assert frozen_test_hash(df.assign(species_code=relabelled), noise) != base
    changed[in_test] = "0" * 64
    assert frozen_test_hash(df.assign(sha256=changed), noise) != base


def test_frozen_split_is_not_overwritten(tmp_path, monkeypatch) -> None:
    hash_file = tmp_path / "TEST_SPLIT_HASH"
    hash_file.write_text("abc\n")
    monkeypatch.setattr(split_module, "HASH_FILE", hash_file)
    with pytest.raises(SplitFrozenError):
        write_split(force=False)


# --- The committed manifests themselves (they are in git, so CI checks the real dataset) ---


@pytest.fixture(scope="module")
def manifests() -> tuple[pd.DataFrame, pd.DataFrame]:
    return load_recordings(), load_noise()


def test_split_no_leakage(manifests) -> None:
    birds, noise = manifests
    for df, key in ((birds, "recordist"), (birds, "source_id"), (noise, "group")):
        assert df["split"].notna().all()
        assert leaks(df, key) == []


def test_every_species_has_three_authors_in_val_and_test(manifests) -> None:
    birds, _ = manifests
    authors = birds.groupby(["species_code", "split"])["recordist"].nunique().unstack()
    assert len(authors) == 15
    assert authors[["val", "test"]].min(axis=None) >= 3


def test_test_split_is_the_frozen_one(manifests) -> None:
    assert frozen_test_hash(*manifests) == split_module.HASH_FILE.read_text().strip()
