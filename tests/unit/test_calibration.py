"""P4-T7, P4-T2: temperature scaling and the check with added noise."""

import numpy as np
import pytest
import torch

from audio_core.config import PreprocessingConfig
from audio_core.features import normalise
from birdsound_ml.evaluation.robustness import noisy, scores
from birdsound_ml.evaluation.temperature import fit_temperature, log_loss, rescale
from birdsound_ml.training.loop import Predictions
from birdsound_ml.training.loss import Objective


def _overconfident(temperature: float) -> tuple[np.ndarray, np.ndarray]:
    """Honest probabilities, answers drawn from them, and the same logits made bolder."""
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1.5, (4000, 5))
    targets = (rng.random(logits.shape) < 1 / (1 + np.exp(-logits))).astype(float)
    return 1 / (1 + np.exp(-logits * temperature)), targets


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.5])
def test_the_distortion_is_found_and_undone(temperature: float) -> None:
    probabilities, targets = _overconfident(temperature)
    masks = np.ones_like(targets)
    found = fit_temperature(probabilities, targets, masks)
    assert found == pytest.approx(temperature, rel=0.05)
    fixed = rescale(probabilities, found)
    assert log_loss(fixed, targets, masks) <= log_loss(probabilities, targets, masks)


def test_scaling_keeps_the_order() -> None:
    probabilities = np.array([0.0, 0.01, 0.4, 0.5, 0.9, 1.0])
    scaled = rescale(probabilities, 2.0)
    assert (np.diff(scaled) > 0).all()
    assert scaled[3] == pytest.approx(0.5)


def test_unknown_labels_do_not_count() -> None:
    probabilities, targets = _overconfident(2.0)
    masks = np.ones_like(targets)
    masks[:, 0] = 0
    spoiled = targets.copy()
    spoiled[:, 0] = 1 - spoiled[:, 0]
    assert fit_temperature(probabilities, spoiled, masks) == pytest.approx(
        fit_temperature(probabilities, targets, masks)
    )


def test_noise_is_added_at_the_given_level_and_is_the_same_every_time() -> None:
    # without normalisation by the peak, decibels can be read back from the result
    config = PreprocessingConfig(subtract_peak=False).with_normalisation(mean=0.0, std=1.0)
    birds, noise = torch.full((3, 1, 4, 6), -20.0), torch.full((2, 1, 4, 6), -50.0)
    loader = [(birds, torch.ones(3, 2), torch.ones(3, 2))]

    ((clean, _, _),) = noisy(loader, noise, config, None)
    assert torch.equal(clean, normalise(birds, config))
    ((mixed, _, _),) = noisy(loader, noise, config, 0.0)  # as loud as the bird: +3 dB
    torch.testing.assert_close(mixed, birds + 10 * np.log10(2))
    ((again, _, _),) = noisy(loader, noise, config, 0.0)
    assert torch.equal(mixed, again)


def test_thresholds_come_from_the_clean_windows() -> None:
    targets = np.tile(np.eye(2, dtype=np.float32), (12, 1))
    clean = np.where(targets == 1, 4.0, -4.0).astype(np.float32)
    # the ranking is still perfect, but nothing reaches the threshold any more
    quiet = clean - 8.0
    masks = np.ones_like(targets)
    table = scores([Predictions(x, targets, masks, Objective()) for x in (clean, quiet)])
    assert table["macro_f1"].tolist() == [1.0, 0.0]
    assert table["macro_map"].tolist() == [1.0, 1.0]
