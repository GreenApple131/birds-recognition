"""Predictions for whole recordings, step by step as in the service.

decode -> all windows -> features -> model -> silence, smoothing, the best moment. Nothing comes
from the feature cache: it holds only the selected windows, and choosing them needs no label
but does flatter the model on long recordings with much silence.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor, normalise
from audio_core.io import decode
from audio_core.postprocess import PostprocessConfig, recording_scores, silence
from audio_core.windows import make_windows
from birdsound_ml.data.feature_cache import Recording
from birdsound_ml.training.loss import Objective

BATCH = 64

type Array = npt.NDArray[np.floating]


@dataclass(frozen=True)
class RecordingPredictions:
    recordings: list[Recording]
    probabilities: Array  # [recordings, classes]
    targets: Array
    masks: Array
    windows: pd.DataFrame  # source_id, start_s: one row per window
    window_probabilities: Array  # [windows, classes], before smoothing


type _Item = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


class _RecordingWindows(Dataset[_Item]):
    """All windows of one recording: model input ``[n, 1, mel, time]``, their loudest points in
    dB and start times."""

    def __init__(self, recordings: Sequence[Recording], config: PreprocessingConfig) -> None:
        self._recordings = recordings
        self._config = config

    def __len__(self) -> int:
        return len(self._recordings)

    def __getitem__(self, i: int) -> _Item:
        signal = decode(self._recordings[i].path, sample_rate=self._config.sample_rate)
        windows, starts = make_windows(signal, self._config)
        features = FeatureExtractor(self._config)(windows)
        peaks = features.amax(dim=(1, 2, 3))
        return normalise(features, self._config), peaks, torch.from_numpy(starts)


def recording_loader[T](recordings: Dataset[T], workers: int) -> DataLoader[T]:
    return DataLoader(
        recordings, batch_size=None, num_workers=workers, worker_init_fn=_start_sharing
    )


def _start_sharing(_worker: int) -> None:
    """Let a worker start the helper process of torch before its first ffmpeg.

    On macOS torch hands tensors over through ``torch_shm_manager``, which it starts with the
    first tensor, in a thread of its own. If ffmpeg starts at the same moment, the helper can
    inherit the pipe on which Python waits for ffmpeg to start, and keeps it open: the worker
    then waits forever, and the time limit of ``decode`` has not begun yet.
    """
    torch.zeros(1).share_memory_()


@torch.inference_mode()
def predict_recordings(
    model: torch.nn.Module,
    objective: Objective,
    recordings: list[Recording],
    config: PreprocessingConfig,
    codes: Sequence[str],
    *,
    device: str,
    workers: int = 0,
    postprocess: PostprocessConfig = PostprocessConfig(),  # noqa: B008 - immutable
) -> RecordingPredictions:
    model = model.to(device).eval()
    loader = recording_loader(_RecordingWindows(recordings, config), workers)
    per_recording: list[Array] = []
    starts: list[Array] = []
    for features, peaks, start in loader:
        logits = [model(part.to(device)).cpu() for part in torch.split(features, BATCH)]
        probabilities = objective.probabilities(torch.cat(logits)).numpy()
        if config.frontend == "logmel":  # PCEN has no level to tell silence by
            probabilities = silence(probabilities, peaks.numpy(), postprocess)
        per_recording.append(probabilities)
        starts.append(start.numpy())
    ids = [r.source_id for r in recordings]
    return RecordingPredictions(
        recordings=recordings,
        probabilities=np.stack([recording_scores(p, postprocess) for p in per_recording]),
        targets=np.array([[c in r.labels for c in codes] for r in recordings], dtype=np.float32),
        masks=np.array(
            [[c not in r.secondary for c in codes] for r in recordings], dtype=np.float32
        ),
        windows=pd.DataFrame(
            {
                "source_id": np.repeat(ids, [len(s) for s in starts]),
                "start_s": np.concatenate(starts),
            }
        ),
        window_probabilities=np.concatenate(per_recording),
    )
