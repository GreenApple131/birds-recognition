"""BirdCNN: shapes, size, the masked loss, and the ability to learn at all."""

import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from birdsound_ml.training.config import ModelConfig
from birdsound_ml.training.loss import masked_bce
from birdsound_ml.training.model import AvgMaxPool, BirdCNN, build_model, head_parameters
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


def test_avgmax_pooling_notices_a_short_event() -> None:
    """The same strength in 1 of 248 cells: the average hardly moves, the maximum does."""
    quiet = torch.zeros(1, 1, 8, 31)
    call = quiet.clone()
    call[0, 0, 3, 12] = 1.0
    assert (AvgMaxPool()(call) - AvgMaxPool()(quiet)).item() == pytest.approx(1 + 1 / 248)

    model = build_model(ModelConfig(pooling="avgmax"), 15)
    assert model(torch.randn(2, 1, 128, 501)).shape == (2, 15)
    assert sum(p.numel() for p in model.parameters()) == 392_655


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


# --- Models from timm (without the download of weights) ---


@pytest.mark.parametrize("architecture", ["resnet18", "efficientnet_b0"])
def test_pretrained_architectures_take_spectrograms(architecture: str) -> None:
    config = ModelConfig.model_validate({"architecture": architecture})
    model = build_model(config, 15, pretrained=False).eval()
    assert model(torch.randn(2, 1, 128, 501)).shape == (2, 15)
    # The head is new, the rest is not: they may get different learning rates
    assert 0 < sum(p.numel() for p in head_parameters(model)) < 20_000


@pytest.mark.parametrize("architecture", ["resnet18", "efficientnet_b0"])
def test_pooling_of_pretrained_architectures_can_be_chosen(architecture: str) -> None:
    """``avgmax`` must not be ignored without a word when the network is not ours."""
    torch.manual_seed(0)
    windows = torch.randn(2, 1, 128, 501)
    config = ModelConfig.model_validate({"architecture": architecture})
    average = build_model(config, 15, pretrained=False).eval()
    both = build_model(config.model_copy(update={"pooling": "avgmax"}), 15, pretrained=False).eval()
    both.load_state_dict(average.state_dict())  # same weights, so only the pooling differs
    with torch.no_grad():
        assert not torch.allclose(average(windows), both(windows))


def test_frozen_backbone_changes_only_its_head() -> None:
    config = ModelConfig(architecture="resnet18", frozen_backbone=True)
    torch.manual_seed(0)
    model = build_model(config, 15, pretrained=False)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    batch = (torch.randn(4, 1, 64, 64), torch.eye(15)[:4], torch.ones(4, 15))
    overfit_batch(model, batch, steps=3)
    changed = {n for n, v in model.state_dict().items() if not torch.equal(v, before[n])}
    # Not even the running statistics of BatchNorm
    assert changed == {"model.fc.weight", "model.fc.bias"}
