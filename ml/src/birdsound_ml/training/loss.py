"""What the outputs of the model mean, and the loss that teaches them."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

type Kind = Literal["multilabel", "multiclass"]


def masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy averaged over the known labels (``mask == 1``)."""
    loss = binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * mask).sum() / mask.sum()


def masked_cross_entropy(
    logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Cross-entropy over the species and a last class "noise".

    A species that may sound in the background is taken out of the competition, otherwise the
    model would be told that it is absent.
    """
    noise = (target.sum(dim=1) == 0).long()
    labels = torch.where(noise == 1, target.shape[1], target.argmax(dim=1))
    unknown = torch.nn.functional.pad(mask == 0, (0, 1), value=False)
    return cross_entropy(logits.masked_fill(unknown, float("-inf")), labels)


@dataclass(frozen=True)
class Objective:
    """multilabel: an independent yes or no for every species, noise is "no" to all.
    multiclass: exactly one of the species or noise (the alternative of ADR-0005)."""

    kind: Kind = "multilabel"

    def outputs(self, species: int) -> int:
        return species + (self.kind == "multiclass")

    def loss(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        function = masked_bce if self.kind == "multilabel" else masked_cross_entropy
        return function(logits, target, mask)

    def probabilities(self, logits: torch.Tensor) -> torch.Tensor:
        """``[n, species]``: the noise output, if there is one, is left out."""
        if self.kind == "multilabel":
            return logits.sigmoid()
        return logits.softmax(dim=1)[:, :-1]
