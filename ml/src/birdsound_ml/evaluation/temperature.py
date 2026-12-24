"""Temperature scaling (P4-T7): one number that makes all answers bolder or more careful.

The logit is divided by it before the sigmoid. The order of the answers stays, so no ranking
metric changes, only how far the probabilities are from 0.5.
"""

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize_scalar  # type: ignore[import-untyped]

type Array = npt.NDArray[np.floating]

LIMITS = (0.2, 5.0)
_EDGE = 1e-7  # a probability of exactly 0 or 1 has no logit


def rescale(probabilities: Array, temperature: float) -> Array:
    p = np.clip(probabilities.astype(np.float64), _EDGE, 1 - _EDGE)
    result: Array = 1 / (1 + np.exp(-np.log(p / (1 - p)) / temperature))
    return result


def log_loss(probabilities: Array, targets: Array, masks: Array) -> float:
    """Mean binary cross-entropy of the known labels, the loss of the training."""
    p = np.clip(probabilities.astype(np.float64), _EDGE, 1 - _EDGE)
    loss = -(targets * np.log(p) + (1 - targets) * np.log(1 - p))
    return float((loss * masks).sum() / masks.sum())


def fit_temperature(probabilities: Array, targets: Array, masks: Array) -> float:
    """The temperature with the lowest loss. Use the validation split only."""

    def loss(log_temperature: float) -> float:
        return log_loss(rescale(probabilities, np.exp(log_temperature)), targets, masks)

    # by the logarithm: twice as bold and twice as careful are equally far from 1
    found = minimize_scalar(loss, bounds=np.log(LIMITS), method="bounded")
    return float(np.exp(found.x))
