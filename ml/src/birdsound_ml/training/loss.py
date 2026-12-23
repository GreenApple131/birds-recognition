"""The training loss."""

import torch
from torch.nn.functional import binary_cross_entropy_with_logits


def masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy averaged over the known labels (``mask == 1``)."""
    loss = binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * mask).sum() / mask.sum()
