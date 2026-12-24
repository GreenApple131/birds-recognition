"""File in, birds out: the whole path of the service, also used to check a model package.

Needs ``audio-core[dsp,onnx]``.
"""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from audio_core.features import FeatureExtractor, normalise
from audio_core.io import decode
from audio_core.model_package import CONFIG_FILE, MODEL_FILE, load_model_config
from audio_core.postprocess import Detection, find_detections, silence
from audio_core.windows import make_windows

_BATCH = 32

type Array = npt.NDArray[np.floating]


@dataclass(frozen=True)
class Analysis:
    duration_s: float
    starts_s: Array  # [windows]
    probabilities: Array  # [windows, classes], before smoothing
    detections: list[Detection]
    peak_dbfs: float
    timings_s: dict[str, float]  # features, inference, postprocess


@contextmanager
def _timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] += time.perf_counter() - started


class Analyzer:
    """A loaded model package. Create once per process: loading takes longer than inference."""

    def __init__(self, directory: Path, *, threads: int = 0) -> None:
        """``threads``: CPU threads of ONNX Runtime, 0 lets it take all cores."""
        self.config = load_model_config(directory / CONFIG_FILE)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = ort.InferenceSession(
            directory / MODEL_FILE, options, providers=["CPUExecutionProvider"]
        )
        outputs = self._session.get_outputs()[0].shape[1]
        if outputs != len(self.config.labels):
            raise ValueError(f"{outputs} model outputs for {len(self.config.labels)} labels")
        self._input = self._session.get_inputs()[0].name
        self._extract = FeatureExtractor(self.config.preprocessing)
        self._thresholds = np.array([self.config.thresholds[c] for c in self.config.labels])

    def analyse(
        self,
        path: Path,
        *,
        max_duration_s: float | None = None,
        on_progress: Callable[[float], None] = lambda _: None,
    ) -> Analysis:
        """Raises the errors of ``audio_core.io`` for files that cannot be analysed."""
        rate = self.config.preprocessing.sample_rate
        return self.analyse_signal(
            decode(path, sample_rate=rate, max_duration_s=max_duration_s), on_progress=on_progress
        )

    def analyse_signal(
        self,
        signal: npt.NDArray[np.float32],
        *,
        on_progress: Callable[[float], None] = lambda _: None,
    ) -> Analysis:
        """Decoded audio in. ``on_progress`` gets the finished share of the work, 0 to 1."""
        config = self.config
        windows, starts = make_windows(signal, config.preprocessing)
        peaks, probabilities = [], []
        timings = dict.fromkeys(("features", "inference", "postprocess"), 0.0)
        # batch by batch: spectrograms of a ten-minute recording would take 60 MB at once
        for i in range(0, len(windows), _BATCH):
            with _timed(timings, "features"):
                features = self._extract(windows[i : i + _BATCH])
                peaks.append(features.amax(dim=(1, 2, 3)).numpy())
                normalised = normalise(features, config.preprocessing).numpy()
            with _timed(timings, "inference"):
                probabilities.append(self.predict(normalised))
            on_progress(min(i + _BATCH, len(windows)) / len(windows))
        with _timed(timings, "postprocess"):
            return self._summary(
                signal, starts, np.concatenate(peaks), np.concatenate(probabilities), timings
            )

    def _summary(
        self,
        signal: Array,
        starts: Array,
        peaks: Array,
        probabilities: Array,
        timings: dict[str, float],
    ) -> Analysis:
        config = self.config
        if config.preprocessing.frontend == "logmel":  # PCEN has no level to tell silence by
            probabilities = silence(probabilities, peaks, config.postprocess)
        duration_s = len(signal) / config.preprocessing.sample_rate
        detections = find_detections(
            probabilities,
            starts,
            self._thresholds,
            config.postprocess,
            window_s=config.preprocessing.window_s,
            duration_s=duration_s,
        )
        peak = max(float(np.abs(signal).max()), 1e-6)  # digital silence: -120 dB, not -inf
        level = 20 * float(np.log10(peak))
        return Analysis(duration_s, starts, probabilities, detections, level, timings)

    def predict(self, features: npt.NDArray[np.float32]) -> Array:
        """Normalised features ``[n, 1, mel, time]`` to probabilities ``[n, classes]``."""
        logits = [
            self._session.run(None, {self._input: features[i : i + _BATCH]})[0]
            for i in range(0, len(features), _BATCH)
        ]
        scaled = np.concatenate(logits) / self.config.temperature
        result: Array = 1.0 / (1.0 + np.exp(-scaled))
        return result
