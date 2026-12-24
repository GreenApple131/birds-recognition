"""The outline of a recording for the player on the result page."""

import numpy as np
import numpy.typing as npt

POINTS = 1000


def outline(signal: npt.NDArray[np.float32], *, points: int = POINTS) -> list[int]:
    """The loudest sample of each of ``points`` equal parts, 0-100 relative to the loudest one.

    The browser could compute it, but it would have to download and decode the whole file
    first: ten minutes of audio take 100 MB in its memory.
    """
    points = min(points, len(signal))
    starts = np.linspace(0, len(signal), points, endpoint=False).astype(np.int64)
    peaks = np.maximum.reduceat(np.abs(signal), starts)
    loudest = float(peaks.max())
    if loudest == 0.0:
        return [0] * points
    return [int(v) for v in np.round(peaks / loudest * 100)]
