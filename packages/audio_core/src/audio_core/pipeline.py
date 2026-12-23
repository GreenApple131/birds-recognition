"""File in, birds out: the whole path of the service, also used to check a model package.

Needs ``audio-core[dsp,onnx]``.
"""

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

    def analyse(self, path: Path, *, max_duration_s: float | None = None) -> Analysis:
        """Raises the errors of ``audio_core.io`` for files that cannot be analysed."""
        config = self.config
        signal = decode(
            path, sample_rate=config.preprocessing.sample_rate, max_duration_s=max_duration_s
        )
        windows, starts = make_windows(signal, config.preprocessing)
        features = self._extract(windows)
        peaks = features.amax(dim=(1, 2, 3)).numpy()
        probabilities = self.predict(normalise(features, config.preprocessing).numpy())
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
        return Analysis(duration_s, starts, probabilities, detections)

    def predict(self, features: npt.NDArray[np.float32]) -> Array:
        """Normalised features ``[n, 1, mel, time]`` to probabilities ``[n, classes]``."""
        logits = [
            self._session.run(None, {self._input: features[i : i + _BATCH]})[0]
            for i in range(0, len(features), _BATCH)
        ]
        scaled = np.concatenate(logits) / self.config.temperature
        result: Array = 1.0 / (1.0 + np.exp(-scaled))
        return result
