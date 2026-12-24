"""Reference: a linear classifier on the embeddings of Perch 2.0 (P4-T5).

    uv run python -m birdsound_ml.evaluation.perch embed train val     # ~0.2 s per window, once
    uv run python -m birdsound_ml.evaluation.perch evaluate            # seconds

Perch (Google DeepMind, Apache 2.0) has learned from recordings of 15 000 species. It is not a
rival but a ceiling: where it fails too, the reason is in our data and not in our model. It is
used as it is; only the logistic regression on top learns from our train windows.

It hears the same windows as our model, and the answer about a recording is put together by the
same code, so the rows of the table can be compared.
"""

import argparse
import json
import logging
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audio_core.config import PreprocessingConfig
from audio_core.io import decode
from audio_core.postprocess import PostprocessConfig, recording_scores
from audio_core.windows import make_windows
from birdsound_ml.config import load_preprocessing
from birdsound_ml.data.downloader import sha256_file
from birdsound_ml.data.feature_cache import FeatureCache, Recording, list_recordings, open_cache
from birdsound_ml.data.manifest import load_noise, load_recordings
from birdsound_ml.data.species import load_species
from birdsound_ml.evaluation.inference import RecordingPredictions
from birdsound_ml.evaluation.metrics import macro_average_precision, pick_thresholds
from birdsound_ml.evaluation.report import SplitResult, write_metrics
from birdsound_ml.paths import DATA_DIR, INTERIM_DIR, RUNS_DIR
from birdsound_ml.training.dataset import CachedWindowDataset
from birdsound_ml.training.loop import Predictions
from birdsound_ml.training.loss import Objective
from birdsound_ml.training.sweep import add_row

type Array = npt.NDArray[np.floating]

# An ONNX conversion of the TFLite model from Kaggle; its author compared the outputs of both.
URL = (
    "https://huggingface.co/justinchuby/Perch-onnx/resolve/"
    "da88bf8c37c0b3068fc706fe509f633b9fbd28c1/perch_v2.onnx"
)
SHA256 = "bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f"
MODEL = DATA_DIR / "external" / "perch_v2.onnx"
EMBEDDINGS_DIR = INTERIM_DIR / "perch"
RUN_DIR = RUNS_DIR / "perch-2.0"  # the same files as after a training run
TARGET_PEAK = 0.25  # the authors' own code scales every window to it
ALPHAS = (100.0, 1_000.0, 3_000.0, 10_000.0, 30_000.0, 100_000.0)  # larger = simpler classifier

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Embeddings:
    vectors: Array  # [windows, 1536]
    source_ids: npt.NDArray[np.str_]
    starts_s: Array


def open_model(threads: int) -> ort.InferenceSession:
    if not MODEL.exists():
        MODEL.parent.mkdir(parents=True, exist_ok=True)
        logger.info("downloading Perch 2.0, 409 MB")
        part = MODEL.with_suffix(".part")
        urllib.request.urlretrieve(URL, part)
        if sha256_file(part) != SHA256:
            part.unlink()
            raise ValueError("the downloaded model is not the expected file")
        part.rename(MODEL)
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])


def scale(windows: Array) -> Array:
    """Every window as loud as Perch expects; silence stays silence."""
    peaks = np.abs(windows).max(axis=-1, keepdims=True)
    result: Array = np.where(peaks > 0, windows * TARGET_PEAK / np.maximum(peaks, 1e-9), windows)
    return result


def embed(
    session: ort.InferenceSession,
    recordings: Sequence[Recording],
    config: PreprocessingConfig,
    wanted: dict[str, set[float]] | None,
) -> Embeddings:
    """``wanted``: start times per recording; ``None`` means every window, as in the service."""
    vectors, ids, starts = [], [], []
    began = time.monotonic()
    for i, recording in enumerate(recordings, start=1):
        signal = decode(recording.path, sample_rate=config.sample_rate)
        tensor, start = make_windows(signal, config)
        chosen = np.ones(len(start), dtype=bool)
        if wanted is not None:
            mine = np.array(sorted(wanted.get(recording.source_id, ())))
            chosen = np.isin(np.round(start, 3), np.round(mine, 3))
        for window in scale(np.asarray(tensor)[chosen]):
            inputs = {"inputs": window.reshape(1, -1).astype(np.float32)}
            vectors.append(session.run(["embedding"], inputs)[0][0].astype(np.float16))
        ids += [recording.source_id] * int(chosen.sum())
        starts.append(start[chosen])
        if i % 100 == 0:
            left = (time.monotonic() - began) / i * (len(recordings) - i) / 60
            logger.info("%d of %d recordings, %.0f min left", i, len(recordings), left)
    return Embeddings(np.stack(vectors), np.array(ids), np.concatenate(starts))


def fit(vectors: Array, targets: Array, masks: Array, alpha: float) -> Array:
    """One classifier per species, ``[classes, 1537]``: weights and, last, the bias."""
    rows = []
    for i in range(targets.shape[1]):
        known = masks[:, i] == 1  # a species in the background is neither yes nor no
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000),
        )
        model.fit(vectors[known], targets[known, i])
        scaler, classifier = model[0], model[1]
        weights = classifier.coef_[0] / scaler.scale_
        rows.append(np.append(weights, classifier.intercept_[0] - weights @ scaler.mean_))
    return np.stack(rows)


def logits(vectors: Array, weights: Array) -> Array:
    result: Array = vectors.astype(np.float64) @ weights[:, :-1].T + weights[:, -1]
    return result


def predict(vectors: Array, weights: Array) -> Array:
    result: Array = 1 / (1 + np.exp(-logits(vectors, weights)))
    return result


def predict_recordings(
    embeddings: Embeddings, weights: Array, recordings: list[Recording], codes: list[str]
) -> RecordingPredictions:
    """Smoothing and the best moment, exactly as for our model. Its threshold for silence is in
    decibels of the spectrogram and has no use here: validation has no silent windows."""
    probabilities = predict(embeddings.vectors, weights)
    rows = pd.Series(range(len(probabilities))).groupby(embeddings.source_ids).indices
    heard = [r for r in recordings if r.source_id in rows]
    targets, masks = _labels(heard, codes)
    return RecordingPredictions(
        recordings=heard,
        probabilities=np.stack(
            [
                recording_scores(probabilities[np.sort(rows[r.source_id])], PostprocessConfig())
                for r in heard
            ]
        ),
        targets=targets,
        masks=masks,
        windows=pd.DataFrame({"source_id": embeddings.source_ids, "start_s": embeddings.starts_s}),
        window_probabilities=probabilities,
    )


def _labels(recordings: Sequence[Recording], codes: list[str]) -> tuple[Array, Array]:
    targets = np.array([[c in r.labels for c in codes] for r in recordings], dtype=np.float32)
    masks = np.array([[c not in r.secondary for c in codes] for r in recordings], dtype=np.float32)
    return targets, masks


def _save(path: Path, embeddings: Embeddings) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        vectors=embeddings.vectors,
        source_ids=embeddings.source_ids,
        starts_s=embeddings.starts_s,
    )


def load(split: str) -> Embeddings:
    with np.load(EMBEDDINGS_DIR / f"{split}.npz") as file:
        return Embeddings(file["vectors"], file["source_ids"], file["starts_s"])


def evaluate(
    cache: FeatureCache, recordings: list[Recording], codes: list[str], splits: list[str]
) -> tuple[float, list[SplitResult]]:
    """``splits`` starts with "val", where ``alpha`` and the thresholds are chosen."""
    by_id = {r.source_id: r for r in recordings}
    train, val = load("train"), load("val")
    targets, masks = _labels([by_id[i] for i in train.source_ids], codes)
    best: tuple[float, float, Array] | None = None
    for alpha in ALPHAS:
        weights = fit(train.vectors.astype(np.float32), targets, masks, alpha)
        heard = predict_recordings(val, weights, recordings, codes)
        quality = macro_average_precision(heard.probabilities, heard.targets, heard.masks)
        logger.info("alpha=%g: recording macro-mAP %.4f", alpha, quality)
        if best is None or quality > best[0]:
            best = (quality, alpha, weights)
    assert best is not None
    _, alpha, weights = best

    results: list[SplitResult] = []
    for split in splits:
        embeddings = val if split == "val" else load(split)
        heard = predict_recordings(embeddings, weights, recordings, codes)
        thresholds = (
            results[0].thresholds
            if results
            else pick_thresholds(heard.probabilities, heard.targets, heard.masks)
        )
        index = cache.index[cache.index["split"] == split]
        dataset = CachedWindowDataset(cache, codes, split)
        windows = Predictions(
            logits=logits(embeddings.vectors[_find(embeddings, index)], weights).astype(np.float32),
            targets=dataset.targets.numpy(),
            masks=dataset.masks.numpy(),
            objective=Objective(),
        )
        results.append(SplitResult(split, windows, index, heard, thresholds))
    return alpha, results


def _find(embeddings: Embeddings, index: pd.DataFrame) -> npt.NDArray[np.int64]:
    """Rows of the windows that the cache has selected."""
    places = {
        (i, round(float(start), 3)): row
        for row, (i, start) in enumerate(
            zip(embeddings.source_ids.tolist(), embeddings.starts_s, strict=True)
        )
    }
    wanted = zip(index["source_id"], index["start_s"], strict=True)
    return np.array([places[str(i), round(float(start), 3)] for i, start in wanted])


def _train_windows(cache: FeatureCache) -> dict[str, set[float]]:
    rows = cache.index[cache.index["split"] == "train"]
    return {str(i): set(group["start_s"]) for i, group in rows.groupby("source_id")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Perch 2.0 as a reference")
    commands = parser.add_subparsers(dest="command", required=True)
    embedding = commands.add_parser("embed")
    embedding.add_argument("splits", nargs="+", choices=["train", "val", "test"])
    embedding.add_argument("--threads", type=int, default=2)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--test", action="store_true", help="for summary reports only")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    species = load_species()
    codes = [s.code for s in species]
    config = load_preprocessing()
    recordings = list_recordings(load_recordings(), load_noise(), species)
    cache = open_cache(load_recordings(), load_noise(), species, config, "S1")
    if args.command == "evaluate":
        splits = ["val", "test"] if args.test else ["val"]
        alpha, results = evaluate(cache, recordings, codes, splits)
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        write_metrics(RUN_DIR, results, codes)
        metrics = json.loads((RUN_DIR / "metrics.json").read_text(encoding="utf-8"))["val"]
        row: dict[str, object] = {
            "name": "perch_reference",
            "run": RUN_DIR.name,
            "changes": f"Perch 2.0 embeddings + logistic regression, alpha={alpha:g}",
            **{key: round(value, 4) for key, value in metrics.items()},
        }
        add_row(row)
        logger.info("%s", row)
        return 0

    session = open_model(args.threads)
    for split in args.splits:
        # What our model learns from; elsewhere the whole recording, as in the service
        wanted = _train_windows(cache) if split == "train" else None
        mine = [r for r in recordings if r.split == split]
        embeddings = embed(session, mine, config, wanted)
        _save(EMBEDDINGS_DIR / f"{split}.npz", embeddings)
        logger.info("%s: %d windows", split, len(embeddings.vectors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
