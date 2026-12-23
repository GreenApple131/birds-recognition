"""BirdCNN: shapes, size, the masked loss, and the ability to learn at all."""

import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from birdsound_ml.training.loss import masked_bce
from birdsound_ml.training.model import BirdCNN
from birdsound_ml.training.overfit import overfit_batch


def test_number_of_trainable_parameters() -> None:
    """The sum in docs/04-ml-design.md: a layer lost or added by accident changes it."""
    assert sum(p.numel() for p in BirdCNN(15).parameters() if p.requires_grad) == 392_655


def test_one_logit_per_species_for_every_window() -> None:
    model = BirdCNN(15).eval()
    logits = model(100 * torch.randn(3, 1, 128, 501))
    assert logits.shape == (3, 15)
    # Not probabilities: the loss applies the sigmoid itself
    assert logits.min() < 0 or logits.max() > 1


def test_feature_map_before_pooling_keeps_frequency_and_time() -> None:
    assert BirdCNN(15).eval().blocks(torch.zeros(2, 1, 128, 501)).shape == (2, 256, 8, 31)


def test_prediction_does_not_depend_on_the_other_windows_of_the_batch() -> None:
    model = BirdCNN(15).eval()
    batch = torch.randn(4, 1, 128, 501)
    torch.testing.assert_close(model(batch)[2:3], model(batch[2:3]), atol=1e-5, rtol=1e-5)


def test_masked_bce_ignores_unknown_labels() -> None:
    logits = torch.tensor([[2.0, -1.0], [0.5, 3.0]], requires_grad=True)
    target = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    loss = masked_bce(logits, target, mask)
    loss.backward()
    known = binary_cross_entropy_with_logits(logits.flatten()[:3], target.flatten()[:3])
    assert loss.item() == pytest.approx(known.item())
    assert logits.grad is not None
    assert logits.grad[1, 1] == 0


def test_model_can_learn_one_batch_by_heart() -> None:
    """Random labels on noise: only memorising works. A failure means a bug, not bad data.

    Small windows keep it fast; global pooling accepts any size. The full-size check on real
    windows is ``python -m birdsound_ml.training.overfit``.
    """
    torch.manual_seed(0)
    batch = (
        torch.randn(32, 1, 32, 64),
        torch.nn.functional.one_hot(torch.randint(15, (32,)), 15).float(),
        torch.ones(32, 15),
    )
    assert overfit_batch(BirdCNN(15), batch, steps=300, target_loss=0.01)[-1] < 0.01
