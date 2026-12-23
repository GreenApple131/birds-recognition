"""CachedWindowDataset: tensors, targets, masks and class balancing."""

import numpy as np
import pandas as pd
import pytest
import torch

from audio_core.config import PreprocessingConfig
from birdsound_ml.data.feature_cache import FeatureCache
from birdsound_ml.training.dataset import CachedWindowDataset, balanced_sampler

CODES = ["parus_major", "turdus_merula", "corvus_cornix"]
CONFIG = PreprocessingConfig().with_normalisation(mean=-40.0, std=20.0)


@pytest.fixture
def cache(tmp_path) -> FeatureCache:
    """Unbalanced on purpose: 60 / 25 / 5 windows and 30 of noise."""
    rows: list[dict[str, object]] = []
    counts = {"parus_major": 60, "turdus_merula": 25, "corvus_cornix": 5, "noise": 30}
    for label, count in counts.items():
        for i in range(count):
            name = f"{label}_{i}.npy"
            # Peak 0 dB, the rest is below it by a value of its own for every file, so
            # swapping two files cannot go unnoticed
            feature = np.full((128, 501), -len(rows), dtype=np.float16)
            feature[0, 0] = 0
            np.save(tmp_path / name, feature)
            rows.append(
                {
                    "file": name,
                    "source_id": f"{label}{i // 2}",
                    "labels": [] if label == "noise" else [label],
                    "secondary": ["corvus_cornix"] if label == "parus_major" and i == 0 else [],
                    "split": "train",
                }
            )
    rows.append(rows[0] | {"split": "val"})
    return FeatureCache(directory=tmp_path, index=pd.DataFrame(rows), config=CONFIG)


def test_item_shapes_and_normalisation(cache: FeatureCache) -> None:
    dataset = CachedWindowDataset(cache, CODES, "train")
    feature, target, mask = dataset[0]
    assert feature.shape == (1, 128, 501)
    assert feature.dtype == target.dtype == mask.dtype == torch.float32
    for i in (0, 60, 119):
        assert dataset[i][0][0, -1, -1].item() == pytest.approx((40 - i) / 20)


def test_raw_features_and_the_noise_bank_are_the_stored_decibels(cache: FeatureCache) -> None:
    dataset = CachedWindowDataset(cache, CODES, "train", raw=True)
    assert dataset[60][0][0, -1, -1].item() == -60
    bank = dataset.noise_bank()
    assert bank.shape == (30, 1, 128, 501)
    assert bank[:, 0, -1, -1].tolist() == [-float(i) for i in range(90, 120)]


def test_target_is_multi_hot_in_model_output_order(cache: FeatureCache) -> None:
    dataset = CachedWindowDataset(cache, CODES, "train")
    assert dataset[0][1].tolist() == [1.0, 0.0, 0.0]
    assert dataset[60][1].tolist() == [0.0, 1.0, 0.0]


def test_noise_is_the_zero_vector_and_is_not_masked(cache: FeatureCache) -> None:
    _, target, mask = CachedWindowDataset(cache, CODES, "train")[100]
    assert target.tolist() == [0.0, 0.0, 0.0]
    assert mask.tolist() == [1.0, 1.0, 1.0]


def test_mask_is_zero_exactly_for_secondary_species(cache: FeatureCache) -> None:
    dataset = CachedWindowDataset(cache, CODES, "train")
    assert dataset[0][2].tolist() == [1.0, 1.0, 0.0]
    assert dataset[1][2].tolist() == [1.0, 1.0, 1.0]


def test_split_is_respected(cache: FeatureCache) -> None:
    assert len(CachedWindowDataset(cache, CODES, "train")) == 120
    assert len(CachedWindowDataset(cache, CODES, "val")) == 1


def test_sampler_balances_species_and_keeps_the_noise_share(cache: FeatureCache) -> None:
    dataset = CachedWindowDataset(cache, CODES, "train")
    generator = torch.Generator().manual_seed(0)
    drawn = list(balanced_sampler(dataset, 10_000, noise_share=0.2, generator=generator))
    targets = dataset.targets[drawn]
    per_species = targets.sum(dim=0)
    np.testing.assert_allclose(per_species, 8_000 / 3, rtol=0.10)
    assert (targets.sum(dim=1) == 0).float().mean().item() == pytest.approx(0.2, abs=0.02)


def test_sampler_is_for_training_only(cache: FeatureCache) -> None:
    with pytest.raises(ValueError, match="train"):
        balanced_sampler(CachedWindowDataset(cache, CODES, "val"), 10)
