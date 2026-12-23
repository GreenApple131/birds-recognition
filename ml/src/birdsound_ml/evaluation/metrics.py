"""Metrics of multi-label predictions.

Arrays are ``[examples, classes]``; an example is a window or a whole recording. ``masks`` is 0
where the truth is unknown (a species in the background of the recording): such pairs take no
part in any metric. Noise is an example without a single positive.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score

type Array = npt.NDArray[np.floating]

THRESHOLD_GRID = np.arange(0.05, 0.96, 0.05).round(2)
MIN_POSITIVES = 10  # fewer examples say nothing about the best threshold
CALIBRATION_BINS = 15


# --- Without a threshold: how good is the ranking ---


def average_precisions(probabilities: Array, targets: Array, masks: Array) -> Array:
    """Average precision of every class."""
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


# --- With a threshold: is the answer right ---


@dataclass(frozen=True)
class ClassScores:
    precision: Array
    recall: Array
    f1: Array
    support: npt.NDArray[np.int64]  # examples that have the class

    @property
    def macro_f1(self) -> float:
        return float(self.f1.mean())


def per_class_scores(
    probabilities: Array, targets: Array, masks: Array, thresholds: Array
) -> ClassScores:
    predicted, actual, known = probabilities >= thresholds, targets == 1, masks == 1
    hits = (predicted & actual & known).sum(axis=0)
    alarms = (predicted & known).sum(axis=0)
    support = (actual & known).sum(axis=0)
    return ClassScores(
        precision=_ratio(hits, alarms),
        recall=_ratio(hits, support),
        f1=_ratio(2 * hits, alarms + support),
        support=support,
    )


def pick_thresholds(probabilities: Array, targets: Array, masks: Array) -> Array:
    """The threshold of every class that gives the best F1. Use the validation split only."""
    f1 = np.stack(
        [
            per_class_scores(probabilities, targets, masks, np.full(targets.shape[1], t)).f1
            for t in THRESHOLD_GRID
        ]
    )
    # Several thresholds are often equally good; the middle one is the furthest from failing
    best = [np.median(THRESHOLD_GRID[column >= column.max() - 1e-12]) for column in f1.T]
    enough = ((targets == 1) & (masks == 1)).sum(axis=0) >= MIN_POSITIVES
    return np.where(enough, best, 0.5)


def false_alarm_rate(probabilities: Array, targets: Array, thresholds: Array) -> float:
    """Share of the noise examples in which the model names at least one species."""
    noise = targets.sum(axis=1) == 0
    return float((probabilities[noise] >= thresholds).any(axis=1).mean())


# --- Which species is it: examples with exactly one ---


def top_k_accuracy(probabilities: Array, targets: Array, k: int) -> float:
    single = targets.sum(axis=1) == 1
    top = np.argsort(-probabilities[single], axis=1, kind="stable")[:, :k]
    return float((top == targets[single].argmax(axis=1)[:, None]).any(axis=1).mean())


def confusion_matrix(probabilities: Array, targets: Array) -> npt.NDArray[np.int64]:
    """Counts ``[true species, species with the highest probability]``."""
    single = targets.sum(axis=1) == 1
    matrix = np.zeros((targets.shape[1], targets.shape[1]), dtype=np.int64)
    np.add.at(matrix, (targets[single].argmax(axis=1), probabilities[single].argmax(axis=1)), 1)
    return matrix


# --- Can "80 % sure" be trusted ---


@dataclass(frozen=True)
class Calibration:
    """Per confidence bin; empty bins have count 0."""

    confidence: Array
    accuracy: Array
    count: npt.NDArray[np.int64]
    error: float  # ECE: mean |confidence - accuracy|, weighted by the count


def calibration(probabilities: Array, targets: Array, masks: Array) -> Calibration:
    """For the most probable species of every example, which is what a user sees.

    Pooling all 15 outputs instead would flatter the model: most of them are near zero and
    trivially right.
    """
    rows, top = np.arange(len(probabilities)), probabilities.argmax(axis=1)
    known = masks[rows, top] == 1
    confidence = probabilities[rows, top][known].astype(np.float64)
    correct = targets[rows, top][known].astype(np.float64)
    bins = np.minimum((confidence * CALIBRATION_BINS).astype(int), CALIBRATION_BINS - 1)
    count = np.bincount(bins, minlength=CALIBRATION_BINS)
    mean_confidence = _ratio(np.bincount(bins, confidence, CALIBRATION_BINS), count)
    accuracy = _ratio(np.bincount(bins, correct, CALIBRATION_BINS), count)
    error = float((np.abs(mean_confidence - accuracy) * count).sum() / count.sum())
    return Calibration(mean_confidence, accuracy, count, error)


def _ratio(numerator: npt.NDArray[np.number], denominator: npt.NDArray[np.number]) -> Array:
    """0 where the denominator is 0, as scikit-learn does."""
    result: Array = np.divide(
        numerator, denominator, out=np.zeros(len(numerator)), where=denominator > 0
    )
    return result
