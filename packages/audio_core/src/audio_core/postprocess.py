"""From window probabilities to an answer about the recording: one code for evaluation and
serving. Numpy only."""

import numpy as np
import numpy.typing as npt


def recording_scores(window_probabilities: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """``[windows, classes]`` to ``[classes]``: the best window decides.

    A bird that sings once in five minutes is in the recording; an average would lose it.
    """
    result: npt.NDArray[np.floating] = window_probabilities.max(axis=0)
    return result
