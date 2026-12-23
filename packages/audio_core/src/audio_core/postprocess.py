"""From window probabilities to an answer about the recording: one code for evaluation and
serving. Numpy only.

silence -> smoothing -> thresholds -> merging of neighbours -> summary per species

Thresholds are fitted on the output of these very steps, so changing ``PostprocessConfig``
means fitting them again.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

type Array = npt.NDArray[np.floating]


class PostprocessConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # A window whose loudest point is below this holds no sound at all. The quietest window
    # with a bird in our data reaches -40 dB, digital silence is at -100 dB.
    silence_db: float = -60.0
    smoothing_windows: int = Field(default=3, gt=0)
    max_gap_windows: int = Field(default=1, ge=0)


@dataclass(frozen=True)
class Detection:
    species: int  # index of the model output
    start_s: float
    end_s: float
    confidence: float  # of its best window, after smoothing


@dataclass(frozen=True)
class SpeciesSummary:
    species: int
    max_confidence: float
    total_duration_s: float
    detections_count: int


def silence(probabilities: Array, peaks_db: Array, config: PostprocessConfig) -> Array:
    """Nobody sings in a silent window, whatever the model says (it never saw one, Q-29)."""
    return np.where(peaks_db[:, None] < config.silence_db, 0.0, probabilities)


def smooth(probabilities: Array, windows: int) -> Array:
    """Centred moving average over time; at the edges over the windows that exist."""
    n, before = len(probabilities), (windows - 1) // 2
    total = np.vstack([np.zeros(probabilities.shape[1]), np.cumsum(probabilities, axis=0)])
    first = np.maximum(np.arange(n) - before, 0)
    last = np.minimum(np.arange(n) + windows - before, n)
    mean: Array = (total[last] - total[first]) / (last - first)[:, None]
    return mean.clip(0.0, 1.0)  # running sums leave rounding errors around 0 and 1


def recording_scores(probabilities: Array, config: PostprocessConfig) -> Array:
    """``[windows, classes]`` to ``[classes]``: the best moment decides.

    A bird that sings once in five minutes is in the recording; an average would lose it.
    """
    result: Array = smooth(probabilities, config.smoothing_windows).max(axis=0)
    return result


def find_detections(
    probabilities: Array,
    starts_s: Array,
    thresholds: Array,
    config: PostprocessConfig,
    *,
    window_s: float,
    duration_s: float,
) -> list[Detection]:
    """When each species is heard: intervals sorted by time, never overlapping per species."""
    smoothed = smooth(probabilities, config.smoothing_windows)
    detections = []
    for species in range(smoothed.shape[1]):
        above = np.flatnonzero(smoothed[:, species] >= thresholds[species])
        for run in _runs(above, starts_s, config.max_gap_windows, window_s):
            end = min(float(starts_s[run[-1]]) + window_s, duration_s)
            confidence = float(smoothed[run, species].max())
            detections.append(Detection(species, float(starts_s[run[0]]), end, confidence))
    return sorted(detections, key=lambda d: (d.start_s, d.species))


def summarise(detections: Sequence[Detection]) -> list[SpeciesSummary]:
    """One line per species, the most certain first."""
    result = []
    for species in {d.species for d in detections}:
        mine = [d for d in detections if d.species == species]
        result.append(
            SpeciesSummary(
                species=species,
                max_confidence=max(d.confidence for d in mine),
                total_duration_s=sum(d.end_s - d.start_s for d in mine),
                detections_count=len(mine),
            )
        )
    return sorted(result, key=lambda s: (-s.max_confidence, s.species))


def _runs(
    above: npt.NDArray[np.intp], starts_s: Array, max_gap: int, window_s: float
) -> list[npt.NDArray[np.intp]]:
    """Split window numbers where the pause is too long. Windows that touch always belong
    together: with a small hop two of them can overlap although others lie between."""
    if above.size == 0:
        return []
    skipped = np.diff(above) - 1
    apart = starts_s[above[1:]] > starts_s[above[:-1]] + window_s
    return np.split(above, np.flatnonzero((skipped > max_gap) & apart) + 1)
