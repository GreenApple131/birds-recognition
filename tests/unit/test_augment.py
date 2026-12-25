"""Augmentations: each does what its name says, and only that."""

from typing import Any

import pytest
import torch

from audio_core.config import PreprocessingConfig
from birdsound_ml.training.augment import Augmenter, mix_background, mixup, shift_time
from birdsound_ml.training.config import AugmentConfig

CONFIG = PreprocessingConfig().with_normalisation(mean=-40.0, std=20.0)
MEL, FRAMES = 128, 501


def augmenter(noise: torch.Tensor | None = None, **parameters: Any) -> Augmenter:
    return Augmenter(AugmentConfig.model_validate(parameters), CONFIG, seed=0, noise=noise)


def batch(n: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    features = torch.randn(n, 1, MEL, FRAMES) * 10 - 50
    return features, torch.eye(15)[:n].repeat(1, 1)[:n], torch.ones(n, 15)


def test_without_augmentations_only_normalisation_remains() -> None:
    features, target, mask = batch()
    out, t, m = augmenter()(features, target, mask)
    peak = features.amax(dim=(-2, -1), keepdim=True)
    torch.testing.assert_close(out, (features - peak + 40) / 20)
    assert torch.equal(t, target)
    assert torch.equal(m, mask)


def test_time_shift_is_cyclic_and_different_for_every_window() -> None:
    features = torch.arange(FRAMES).float().expand(6, 1, MEL, FRAMES)
    offsets = torch.tensor([0, 1, -1, 100, -100, 50])
    shifted = shift_time(features, offsets)
    for i, offset in enumerate(offsets.tolist()):
        assert torch.equal(shifted[i], torch.roll(features[i], offset, dims=-1))


def test_shift_stays_within_its_limit() -> None:
    features = torch.arange(FRAMES).float().expand(64, 1, MEL, FRAMES).clone()
    out, _, _ = augmenter(time_shift_s=1.0)(features, torch.zeros(64, 15), torch.ones(64, 15))
    start = out[:, 0, 0].argmin(dim=-1)  # where frame 0 has moved
    distance = torch.minimum(start, FRAMES - start)
    assert distance.max() <= 100  # 1 s = 100 frames
    assert distance.max() > 50
    assert len(set(start.tolist())) > 20


def test_masks_have_at_most_the_given_width_and_hide_whole_bands() -> None:
    features, target, mask = batch()
    plain, _, _ = augmenter()(features, target, mask)
    out, _, _ = augmenter(time_masks=1, time_width=40)(features, target, mask)
    changed = (out != plain).squeeze(1)
    assert changed.any()
    assert (changed.any(dim=1) == changed.all(dim=1)).all()  # a column is hidden completely
    assert changed.any(dim=1).sum(dim=1).max() <= 40
    assert (out[(out != plain)] == 0).all()  # 0 is the mean of the training data

    out, _, _ = augmenter(freq_masks=1, freq_width=16)(features, target, mask)
    changed = (out != plain).squeeze(1)
    assert (changed.any(dim=2) == changed.all(dim=2)).all()
    assert 0 < changed.any(dim=2).sum(dim=1).max() <= 16


@pytest.mark.parametrize("snr", [0.0, 20.0])
def test_background_is_added_with_the_requested_snr(snr: float) -> None:
    features, noise = torch.randn(4, 1, MEL, FRAMES) * 5 - 30, torch.randn(4, 1, MEL, FRAMES) - 70
    mixed = mix_background(features, noise, torch.full((4,), snr))
    energy = lambda x: (10 ** (x / 10)).mean(dim=(1, 2, 3))  # noqa: E731
    added = energy(mixed) - energy(features)
    measured = 10 * torch.log10(energy(features) / added)
    torch.testing.assert_close(measured, torch.full((4,), snr), atol=0.05, rtol=0)


def test_background_touches_the_given_share_of_windows_and_no_labels() -> None:
    features, target, mask = (
        torch.zeros(400, 1, 8, 8) - 30,
        torch.zeros(400, 15),
        torch.ones(400, 15),
    )
    noise = torch.randn(10, 1, 8, 8) * 5 - 50
    out, t, _ = augmenter(noise, noise_probability=0.5)(features, target, mask)
    plain, _, _ = augmenter()(features, target, mask)
    share = (out != plain).any(dim=(1, 2, 3)).float().mean().item()
    assert share == pytest.approx(0.5, abs=0.08)
    assert torch.equal(t, target)


def test_background_without_a_noise_bank_is_an_error() -> None:
    with pytest.raises(ValueError, match="noise"):
        augmenter(noise_probability=0.5)


def test_mixup_keeps_both_species_and_unknown_stays_unknown() -> None:
    features = torch.tensor([[[[0.0]]], [[[10.0]]]])
    target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    out, t, m = mixup(features, target, mask, torch.tensor([0.7, 0.7]), torch.tensor([1, 0]))
    assert out.flatten().tolist() == pytest.approx([3.0, 7.0])
    assert t.tolist() == [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    # Species 0 certainly sounds in one of the two. Species 2 is unknown in one of them
    assert m.tolist() == [[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]


def test_overlap_lets_both_birds_be_heard() -> None:
    """Two tones in different bands, equally loud: both stay, and both labels are 1."""
    features = torch.full((2, 1, MEL, FRAMES), -120.0)  # so quiet that only tones have energy
    features[0, 0, 10] = -20.0
    features[1, 0, 90] = -50.0  # recorded 30 dB quieter: the mix must make up for it
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    augment = augmenter(overlap_probability=1.0, overlap_snr_db=(0.0, 0.0))
    # A partner is random and may be the window itself, so take a batch where it is not
    for _ in range(20):
        out, t, _ = augment(features, target, torch.ones(2, 2))
        if t.sum() == 4:
            break
    assert t.tolist() == [[1.0, 1.0], [1.0, 1.0]]
    for window in out[:, 0]:
        assert window[10].mean() == pytest.approx(window[90].mean().item(), abs=0.01)
        assert window[10].mean() > window[50].mean() + 1


@pytest.mark.parametrize("name", ["noise_probability", "overlap_probability"])
def test_sounds_cannot_be_added_to_pcen(name: str) -> None:
    """PCEN values are not decibels: 10 ** (x / 10) of them is no energy."""
    pcen = PreprocessingConfig(frontend="pcen").with_normalisation(mean=0.0, std=1.0)
    config = AugmentConfig.model_validate({name: 0.5})
    with pytest.raises(ValueError, match="logmel"):
        Augmenter(config, pcen, seed=0, noise=torch.zeros(4, 1, MEL, FRAMES))


def test_without_overlap_labels_do_not_change() -> None:
    features, target, mask = batch()
    _, t, m = augmenter(overlap_probability=0.0)(features, target, mask)
    assert torch.equal(t, target)
    assert torch.equal(m, mask)


def test_same_seed_same_augmentations() -> None:
    parameters: dict[str, Any] = {
        "time_masks": 2,
        "freq_masks": 2,
        "time_shift_s": 1.0,
        "mixup_alpha": 0.4,
    }
    data = batch()
    a, b = augmenter(**parameters), augmenter(**parameters)
    first = a(*data)[0]
    assert torch.equal(first, b(*data)[0])
    assert not torch.equal(first, a(*data)[0])  # the next batch is changed differently
