"""Training data from the feature cache: ``(feature, target, mask)`` per window (P3-T1)."""

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from audio_core.features import normalise
from birdsound_ml.data.feature_cache import FeatureCache

Item = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class CachedWindowDataset(Dataset[Item]):
    """One item per cached window.

    - feature ``[1, mel, time]``: normalised with the train statistics of the cache, or with
      ``raw=True`` the decibels as stored, which the augmentations need;
    - target ``[classes]``: multi-hot; noise is the zero vector, not a class of its own;
    - mask ``[classes]``: 0 where the truth is unknown. A species in the background of the
      recording may or may not sound in this very window, so its loss term is dropped.
    """

    def __init__(
        self, cache: FeatureCache, codes: Sequence[str], split: str, *, raw: bool = False
    ) -> None:
        self.split = split
        self._raw = raw
        self._config = cache.config
        rows = cache.index[cache.index["split"] == split]
        self._files = [cache.path(file) for file in rows["file"]]
        self.targets = _multi_hot(rows["labels"].tolist(), codes)
        self.masks = 1.0 - _multi_hot(rows["secondary"].tolist(), codes)

    def __len__(self) -> int:
        return len(self._files)

    def __getitem__(self, i: int) -> Item:
        feature = torch.from_numpy(np.load(self._files[i]).astype(np.float32)).unsqueeze(0)
        if not self._raw:
            feature = normalise(feature, self._config)
        return feature, self.targets[i], self.masks[i]

    def noise_bank(self) -> torch.Tensor:
        """All noise windows ``[n, 1, mel, time]`` in decibels, float16 as stored."""
        rows = (self.targets.sum(dim=1) == 0).nonzero().flatten().tolist()
        return torch.from_numpy(np.stack([np.load(self._files[i]) for i in rows])).unsqueeze(1)


def balanced_sampler(
    dataset: CachedWindowDataset,
    num_samples: int,
    *,
    noise_share: float = 0.2,
    generator: torch.Generator | None = None,
) -> WeightedRandomSampler:
    """Draw every species equally often and noise with probability ``noise_share``.

    For the train split only: val and test keep their natural distribution, because a metric
    on resampled data describes data that does not exist.
    """
    if dataset.split != "train":
        raise ValueError(f"the sampler is for the train split, not {dataset.split!r}")
    is_noise = dataset.targets.sum(dim=1) == 0
    per_class = dataset.targets.sum(dim=0)
    class_weight = (1.0 - noise_share) / (per_class > 0).sum() / per_class.clamp(min=1)
    weights = dataset.targets @ class_weight
    weights[is_noise] = noise_share / is_noise.sum().clamp(min=1)
    return WeightedRandomSampler(weights.tolist(), num_samples, generator=generator)


def _multi_hot(label_lists: Sequence[Sequence[str]], codes: Sequence[str]) -> torch.Tensor:
    position = {code: i for i, code in enumerate(codes)}
    result = torch.zeros(len(label_lists), len(codes))
    for row, labels in enumerate(label_lists):
        for label in labels:
            result[row, position[label]] = 1.0
    return result
