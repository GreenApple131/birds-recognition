"""Metrics of multi-label predictions.

Arrays are ``[examples, classes]``. ``masks`` is 0 where the truth is unknown (a species in the
background of the recording): such pairs take no part in any metric.
"""

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score

type Array = npt.NDArray[np.floating]


def average_precisions(
    probabilities: Array, targets: Array, masks: Array
) -> npt.NDArray[np.float64]:
    """Average precision of every class: the quality of its ranking, without any threshold."""
    result = []
    for i in range(targets.shape[1]):
        known = masks[:, i] == 1
        if not targets[known, i].any():
            raise ValueError(f"class {i} has no positive examples: its precision is undefined")
        result.append(average_precision_score(targets[known, i], probabilities[known, i]))
    return np.array(result, dtype=np.float64)


def macro_average_precision(probabilities: Array, targets: Array, masks: Array) -> float:
    """Mean over classes, so a rare species counts as much as a common one."""
    return float(average_precisions(probabilities, targets, masks).mean())
