"""Feature cache: compute spectrograms once, train from them many times (P2-T7).

    uv run python -m birdsound_ml.data.feature_cache [--strategy S1] [--workers 4]

Layout: ``ml/data/cache/<feature hash>-<strategy>/``
    windows/<source_id>_<start ms>.npy   float16 [mel, time], before normalisation
    index.parquet                        one row per window
    meta.json                            what it was built from

The index keeps the peak, mean and mean square of every window. The normalisation statistics
(``FeatureCache.config``) are computed from them for the config in use, so features and
statistics cannot come apart. For the default strategy the build also writes them to
``ml/configs/preprocessing.yaml``.
"""

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor
from audio_core.io import AudioError, decode
from audio_core.windows import make_windows
from birdsound_ml.config import load_preprocessing, save_preprocessing
from birdsound_ml.data.downloader import DiskFullError, sha256_file
from birdsound_ml.data.manifest import ManifestError, audio_path, load_noise, load_recordings
from birdsound_ml.data.species import Species, load_species
from birdsound_ml.data.window_selection import (
    STRATEGIES,
    select_windows,
    selection_config,
    selection_parameters,
)
from birdsound_ml.paths import CACHE_DIR

logger = logging.getLogger(__name__)


DEFAULT_STRATEGY = "S1"
MIN_FREE_BYTES = 1_500_000_000  # macOS needs room for swap, a full disk stops everything
MAX_SKIPPED_SHARE = 0.01  # a few undecodable files are life, many mean a broken setup

# Background species that sound like one of ours. "Hooded crow absent" is not a safe label
# when a carrion crow calls: the two were long treated as one species.
LOOKALIKES = {"Corvus corone": "corvus_cornix"}


class CacheMismatchError(Exception):
    """The cache was built from other data or with other parameters."""


@dataclass(frozen=True)
class FeatureCache:
    directory: Path
    index: pd.DataFrame
    config: PreprocessingConfig  # with the statistics of this cache's train windows

    def path(self, file: str) -> Path:
        return self.directory / file


@dataclass(frozen=True)
class Recording:
    """One recording. Plain values only: jobs are pickled into worker processes."""

    source_id: str
    path: Path
    sha256: str
    labels: tuple[str, ...]
    secondary: tuple[str, ...]
    split: str
    is_noise: bool


# Rows of the index for one recording, or the reason why it cannot be used
type _Result = list[dict[str, object]] | str


def build_cache(
    birds: pd.DataFrame,
    noise: pd.DataFrame,
    species: Sequence[Species],
    config: PreprocessingConfig,
    strategy: str,
    *,
    root: Path = CACHE_DIR,
    workers: int = 4,
) -> FeatureCache:
    """Build the cache next to its final place, then swap it in: never half a cache."""
    final = _directory(root, config, strategy)
    building = final.with_name(final.name + ".building")
    shutil.rmtree(building, ignore_errors=True)
    (building / "windows").mkdir(parents=True)

    jobs = list_recordings(birds, noise, species)
    work = partial(_process, config=config, strategy=strategy, directory=building)
    rows: list[dict[str, object]] = []
    failed: list[str] = []
    # Results arrive in the order of the jobs, so the index does not depend on timing
    for done, (job, result) in enumerate(zip(jobs, _run(work, jobs, workers), strict=True), 1):
        if isinstance(result, str):
            failed.append(job.source_id)
            logger.warning("%s skipped: %s", job.source_id, result)
        else:
            rows += result
        if done % 100 == 0 and shutil.disk_usage(building).free < MIN_FREE_BYTES:
            shutil.rmtree(building)
            raise DiskFullError(f"less than {MIN_FREE_BYTES / 1e9:g} GB free, the build is removed")
        if done % 500 == 0:
            logger.info("%d/%d recordings", done, len(jobs))

    if len(failed) > MAX_SKIPPED_SHARE * len(jobs):
        raise RuntimeError(f"{len(failed)} of {len(jobs)} recordings cannot be decoded")

    index = pd.DataFrame(rows).assign(feature_hash=config.feature_hash, strategy=strategy)
    index.to_parquet(building / "index.parquet", index=False)
    meta = {
        "fingerprint": _fingerprint(jobs, config, strategy),
        "strategy": strategy,
        "index_hash": index_hash(index),
        "windows": len(index),
        "skipped": failed,
        "ffmpeg": _ffmpeg_version(),
    }
    (building / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(final, ignore_errors=True)
    building.rename(final)
    return FeatureCache(final, index, fit_normalisation(index, config))


def open_cache(
    birds: pd.DataFrame,
    noise: pd.DataFrame,
    species: Sequence[Species],
    config: PreprocessingConfig,
    strategy: str,
    *,
    root: Path = CACHE_DIR,
) -> FeatureCache:
    """The cache of exactly this data and these parameters, or an error: never a similar one."""
    directory = _directory(root, config, strategy)
    if not directory.is_dir():
        raise FileNotFoundError(
            f"no feature cache {directory.name}: run python -m birdsound_ml.data.feature_cache"
        )
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    if meta["fingerprint"] != _fingerprint(
        list_recordings(birds, noise, species), config, strategy
    ):
        raise CacheMismatchError(f"{directory.name} is stale: data or parameters have changed")
    index = pd.read_parquet(directory / "index.parquet")
    return FeatureCache(directory, index, fit_normalisation(index, config))


def ensure_cache(
    birds: pd.DataFrame,
    noise: pd.DataFrame,
    species: Sequence[Species],
    config: PreprocessingConfig,
    strategy: str,
    *,
    root: Path = CACHE_DIR,
    workers: int = 4,
) -> FeatureCache:
    """Open the cache, or build it if there is none. A stale one stays an error."""
    try:
        return open_cache(birds, noise, species, config, strategy, root=root)
    except FileNotFoundError:
        return build_cache(birds, noise, species, config, strategy, root=root, workers=workers)


def _fingerprint(jobs: Sequence[Recording], config: PreprocessingConfig, strategy: str) -> str:
    """SHA-256 of all inputs of a build: files, labels, splits, features and selection."""
    inputs = {
        "recordings": [[j.source_id, j.sha256, j.labels, j.secondary, j.split] for j in jobs],
        "feature_hash": config.feature_hash,
        "strategy": strategy,
        "selection": selection_parameters(),
    }
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def index_hash(index: pd.DataFrame) -> str:
    """SHA-256 of what a training run sees: windows, labels, splits and feature bytes."""
    rows = [
        [r["source_id"], r["start_s"], [*r["labels"]], [*r["secondary"]], r["split"], r["sha256"]]
        for r in _records(index)
    ]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def fit_normalisation(index: pd.DataFrame, config: PreprocessingConfig) -> PreprocessingConfig:
    """Global mean and std over the train split. Val and test must not influence them."""
    train = index[index["split"] == "train"]
    window_mean, mean_square = train["mean"], train["mean_square"]
    if config.frontend == "logmel" and config.subtract_peak:
        peak = train["peak"]
        # E[(x - p)^2] = E[x^2] - 2p E[x] + p^2, so the files need not be read again
        mean_square = mean_square - 2 * peak * window_mean + peak**2
        window_mean = window_mean - peak
    mean = float(window_mean.mean())
    variance = float(mean_square.mean()) - mean**2
    return config.with_normalisation(mean=round(mean, 4), std=round(variance**0.5, 4))


def _directory(root: Path, config: PreprocessingConfig, strategy: str) -> Path:
    return root / f"{config.feature_hash[:16]}-{strategy}"


def list_recordings(
    birds: pd.DataFrame, noise: pd.DataFrame, species: Sequence[Species]
) -> list[Recording]:
    """Both manifests as one list, with labels in the codes of the model."""
    return [*_bird_jobs(birds, species), *_noise_jobs(noise)]


def _bird_jobs(birds: pd.DataFrame, species: Sequence[Species]) -> Iterator[Recording]:
    code_of = LOOKALIKES | {s.latin: s.code for s in species}
    for r in _records(birds.sort_values("source_id")):
        secondary = {code_of[name] for name in r["secondary_species"] if name in code_of}
        yield Recording(
            source_id=r["source_id"],
            path=audio_path(r["local_path"]),
            sha256=r["sha256"],
            labels=(r["species_code"],),
            secondary=tuple(sorted(secondary - {r["species_code"]})),
            split=r["split"],
            is_noise=False,
        )


def _noise_jobs(noise: pd.DataFrame) -> Iterator[Recording]:
    for r in _records(noise.sort_values("source_id")):
        path = audio_path(r["local_path"])
        yield Recording(r["source_id"], path, r["sha256"], (), (), r["split"], is_noise=True)


def _records(df: pd.DataFrame) -> Iterator[dict[str, Any]]:
    for row in df.to_dict("records"):
        yield {str(key): value for key, value in row.items()}


def _run(
    work: Callable[[Recording], _Result], jobs: list[Recording], workers: int
) -> Iterator[_Result]:
    if workers == 1:
        yield from map(work, jobs)
        return
    # "spawn": forking a process that already runs torch threads can deadlock
    with ProcessPoolExecutor(workers, get_context("spawn"), torch.set_num_threads, (1,)) as pool:
        yield from pool.map(work, jobs, chunksize=8)


def _process(
    job: Recording, *, config: PreprocessingConfig, strategy: str, directory: Path
) -> _Result:
    if sha256_file(job.path) != job.sha256:
        raise ManifestError(f"{job.source_id}: the file differs from the manifest")
    # Any part of a noise clip is noise: take all of it, but no second twice
    cut = config.model_copy(update={"hop_s": config.window_s}) if job.is_noise else config
    try:
        windows, starts = make_windows(decode(job.path, sample_rate=config.sample_rate), cut)
    except AudioError as exc:
        return f"{type(exc).__name__}: {exc}"
    if job.is_noise:
        chosen = np.arange(len(starts))
    else:
        logmel = FeatureExtractor(selection_config(config))(windows).numpy()
        chosen = select_windows(logmel, starts, config, strategy)

    features = FeatureExtractor(config)(windows[chosen]).numpy()[:, 0].astype(np.float16)
    rows: list[dict[str, object]] = []
    for feature, start in zip(features, starts[chosen], strict=True):
        file = f"windows/{job.source_id}_{round(start * 1000):06d}.npy"
        np.save(directory / file, feature)
        exact = feature.astype(np.float64)
        rows.append(
            {
                "file": file,
                "source_id": job.source_id,
                "start_s": float(start),
                "labels": list(job.labels),
                "secondary": list(job.secondary),
                "split": job.split,
                "peak": float(exact.max()),
                "mean": float(exact.mean()),
                "mean_square": float((exact**2).mean()),
                "sha256": hashlib.sha256(feature.tobytes()).hexdigest(),
            }
        )
    return rows


def _ffmpeg_version() -> str:
    result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, check=True)
    return result.stdout.split()[2]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the feature cache (P2-T7)")
    parser.add_argument("--strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_preprocessing()
    started = time.monotonic()
    cache = build_cache(
        load_recordings(),
        load_noise(),
        load_species(),
        config,
        args.strategy,
        workers=args.workers,
    )
    size = sum(f.stat().st_size for f in cache.directory.rglob("*.npy"))
    logger.info(
        "%d windows, %.2f GB, %.0f s, index %s, mean %s, std %s",
        len(cache.index),
        size / 1e9,
        time.monotonic() - started,
        index_hash(cache.index)[:16],
        cache.config.norm_mean,
        cache.config.norm_std,
    )
    if args.strategy == DEFAULT_STRATEGY:
        save_preprocessing(cache.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
