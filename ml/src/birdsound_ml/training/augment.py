"""Augmentations of a training batch, computed on the device of the model (P4-T1, P4-T2).

Input is the log-mel in dB as it lies in the cache, because loudness still means something
there: other sounds are added as energy, before the peak is subtracted. The order is
time shift -> second bird -> background -> normalisation -> mixup -> masks.

There is no gain augmentation: with ``subtract_peak`` a louder copy of a window is the same
model input, so it could not change anything.
"""

import torch

from audio_core.config import PreprocessingConfig
from audio_core.features import normalise
from birdsound_ml.training.config import AugmentConfig

type Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class Augmenter:
    """Turns raw cached features into model input. With an empty config it only normalises."""

    def __init__(
        self,
        config: AugmentConfig,
        preprocessing: PreprocessingConfig,
        *,
        seed: int,
        noise: torch.Tensor | None = None,
    ) -> None:
        if config.noise_probability > 0 and noise is None:
            raise ValueError("mixing with background needs the noise windows of the train split")
        if max(config.noise_probability, config.overlap_probability) > 0 and (
            preprocessing.frontend != "logmel"
        ):
            raise ValueError("sounds are added as energy, which only the logmel frontend keeps")
        self._config = config
        self._preprocessing = preprocessing
        self._noise = noise
        # On the CPU, so that the same seed gives the same batches on every device.
        # Public: an interrupted run saves its state
        self.random = torch.Generator().manual_seed(seed)

    def __call__(self, features: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> Batch:
        c, n = self._config, len(features)
        if c.time_shift_s > 0:
            limit = round(c.time_shift_s * self._preprocessing.sample_rate)
            limit //= self._preprocessing.hop_length
            features = shift_time(
                features, torch.randint(-limit, limit + 1, (n,), generator=self.random)
            )
        if c.overlap_probability > 0:
            chosen = (self._uniform(n) < c.overlap_probability).to(features.device)
            partners = torch.randperm(n, generator=self.random).to(features.device)
            low, high = c.overlap_snr_db
            snr = low + (high - low) * self._uniform(n)
            mixed = mix_background(features, features[partners], snr.to(features))
            both, known = _labels_of_both(target, mask, partners)
            features = torch.where(chosen.view(-1, 1, 1, 1), mixed, features)
            target = torch.where(chosen[:, None], both, target)
            mask = torch.where(chosen[:, None], known, mask)
        if c.noise_probability > 0 and self._noise is not None:
            chosen = self._uniform(n) < c.noise_probability
            picks = torch.randint(len(self._noise), (n,), generator=self.random)
            low, high = c.noise_snr_db
            snr = low + (high - low) * self._uniform(n)
            noise = self._noise[picks.to(self._noise.device)].to(features)
            mixed = mix_background(features, noise, snr.to(features))
            features = torch.where(_per_window(chosen, features).bool(), mixed, features)
        features = normalise(features, self._preprocessing)
        if c.mixup_alpha > 0:
            shares = self._beta(c.mixup_alpha, n)
            partners = torch.randperm(n, generator=self.random)
            features, target, mask = mixup(features, target, mask, shares, partners)
        features = self._hide(features, -1, c.time_masks, c.time_width)
        features = self._hide(features, -2, c.freq_masks, c.freq_width)
        return features, target, mask

    def _hide(self, features: torch.Tensor, dim: int, count: int, width: int) -> torch.Tensor:
        """SpecAugment: ``count`` bands of 0 to ``width`` cells become 0, the mean value."""
        n, size = len(features), features.shape[dim]
        for _ in range(count):
            widths = (self._uniform(n) * (width + 1)).floor()
            starts = (self._uniform(n) * (size - widths + 1)).floor()
            cells = torch.arange(size)
            hidden = (cells >= starts[:, None]) & (cells < (starts + widths)[:, None])
            shape = [n, 1, 1, 1]
            shape[dim] = size
            features = features.masked_fill(hidden.view(shape).to(features.device), 0.0)
        return features

    def _uniform(self, n: int) -> torch.Tensor:
        return torch.rand(n, generator=self.random)

    def _beta(self, alpha: float, n: int) -> torch.Tensor:
        """Beta(alpha, alpha) from two gamma draws: torch.distributions takes no generator."""
        concentration = torch.full((2, n), alpha)
        a, b = torch._standard_gamma(concentration, generator=self.random)
        return a / (a + b).clamp(min=1e-8)


def shift_time(features: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Roll every window by its own number of frames; what leaves at one end enters at the other."""
    frames = features.shape[-1]
    source = (torch.arange(frames) - offsets[:, None]) % frames
    index = source[:, None, None, :].expand(features.shape).to(features.device)
    return features.gather(-1, index)


def mix_background(
    features: torch.Tensor, noise: torch.Tensor, snr_db: torch.Tensor
) -> torch.Tensor:
    """Add ``noise`` (dB) so that the mean energy of ``features`` is ``snr_db`` above it.

    Energies of independent sounds add up; decibels do not. Hence dB -> energy -> sum -> dB.
    """
    signal, background = 10 ** (features / 10), 10 ** (noise / 10)
    dims = (1, 2, 3)
    level = signal.mean(dims) / background.mean(dims) / 10 ** (snr_db / 10)
    return 10 * torch.log10(signal + background * _per_window(level, background))


def mixup(
    features: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    shares: torch.Tensor,
    partners: torch.Tensor,
) -> Batch:
    """Blend every window with a partner. Both labels stay 1, however small the share of one:
    that is what made it harmful here (P4-T2). ``overlap`` keeps both birds audible instead."""
    partners = partners.to(features.device)
    share = _per_window(shares, features)
    mixed = share * features + (1 - share) * features[partners]
    return mixed, *_labels_of_both(target, mask, partners)


def _labels_of_both(
    target: torch.Tensor, mask: torch.Tensor, partners: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    both = torch.maximum(target, target[partners])
    # Known if known in both windows, or if the species certainly sounds in one of them
    known = torch.maximum(torch.minimum(mask, mask[partners]), both)
    return both, known


def _per_window(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    return values.to(like).view(-1, 1, 1, 1)
