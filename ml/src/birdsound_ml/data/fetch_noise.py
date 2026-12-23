"""Negatives, the "no bird here" clips (P1-T4).

    uv run python -m birdsound_ml.data.fetch_noise             # sync audio to the manifest
    uv run python -m birdsound_ml.data.fetch_noise --reselect  # new selection -> new manifest

- freefield1010 (ff1010bird, DCASE 2018 Task 3): 10 s field recordings labelled hasbird=0,
  CC BY 4.0. Same kind of audio as the birds, minus the birds: the most useful negatives.
- ESC-50: 5 s clips of outdoor and human sounds, CC BY-NC 3.0. Only the categories below:
  no birds, and nothing that never happens around a phone held outdoors.
"""

import argparse
import hashlib
import io
import logging
import os
import re
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from birdsound_common.settings import load_settings
from birdsound_ml.data.downloader import Downloader, DownloadError, sha256_file
from birdsound_ml.data.manifest import (
    NOISE_COLUMNS,
    NOISE_MANIFEST,
    audio_path,
    load_noise,
    save_noise,
)
from birdsound_ml.data.remote_zip import RemoteZip
from birdsound_ml.data.xc_client import quiet_http_logs
from birdsound_ml.settings import XenoCantoSettings

ESC_COMMIT = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
FF_ZIP_URL = "https://archive.org/download/ff1010bird/ff1010bird_wav.zip"
FF_LABELS_URL = "https://ndownloader.figshare.com/files/10853303"
ESC_RAW_URL = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC_COMMIT}"

# Outdoor / near-the-phone sounds. Left out on purpose:
#   chirping_birds, crow, rooster, hen - they ARE birds: as negatives they would teach the
#     model to answer "nothing" to birdsong (crow even belongs to our corvus_cornix class);
#   indoor-only sounds (vacuum_cleaner, keyboard_typing, ...) - never in the target domain.
ESC_CATEGORIES = (
    "rain", "wind", "thunderstorm", "sea_waves", "water_drops", "pouring_water",
    "crackling_fire", "crickets", "insects", "frog", "dog", "cat", "cow", "sheep", "pig",
    "footsteps", "coughing", "sneezing", "laughing", "clapping", "breathing", "crying_baby",
    "car_horn", "siren", "engine", "train", "airplane", "helicopter", "chainsaw", "hand_saw",
    "church_bells", "fireworks",
)  # fmt: skip
ESC_BIRDS = frozenset({"chirping_birds", "crow", "rooster", "hen"})
ESC_CITATION = "K. J. Piczak, ESC-50: Dataset for Environmental Sound Classification (2015)"
FF_CITATION = (
    "freefield1010 / DCASE 2018 Bird Audio Detection: D. Stowell, Y. Stylianou, M. Wood, "
    "H. Pamula, H. Glotin"
)

logger = logging.getLogger("birdsound_ml.fetch_noise")


def _hash_order(ids: pd.Series, seed: int) -> list[str]:
    return [hashlib.sha256(f"{seed}:{x}".encode()).hexdigest() for x in ids]


def select_freefield(labels: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """``n`` clips labelled "no birds", in a seeded random order. One clip = one original."""
    clips = labels[labels["hasbird"] == 0].copy()
    clips["_order"] = _hash_order(clips["itemid"], seed)
    clips = clips.sort_values("_order").head(n)
    ids = clips["itemid"].astype(str)
    return pd.DataFrame(
        {
            "source": "ff1010bird",
            "source_id": "FF" + ids,
            "category": None,
            "group": "FF" + ids,
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "license": "CC BY 4.0",
            "attribution": FF_CITATION + ", clip " + ids,
            "url": FF_ZIP_URL + "#" + ids + ".wav",
            "duration_s": 10.0,
            "local_path": "data/audio/noise/ff1010bird/" + ids + ".wav",
        }
    )


def select_esc50(meta: pd.DataFrame, per_category: int, seed: int = 42) -> pd.DataFrame:
    """Clips of the allowed categories, taking different originals (``src_file``) first."""
    clips = meta[meta["category"].isin(ESC_CATEGORIES)].copy()
    clips["_order"] = _hash_order(clips["filename"], seed)
    clips = clips.sort_values(["category", "src_file", "_order"])
    clips["_rank"] = clips.groupby(["category", "src_file"]).cumcount()
    clips = (
        clips.sort_values(["category", "_rank", "_order"]).groupby("category").head(per_category)
    )
    src = clips["src_file"].astype(str)
    return pd.DataFrame(
        {
            "source": "esc50",
            "source_id": "ESC" + clips["filename"].str.removesuffix(".wav"),
            "category": clips["category"],
            "group": "ESC" + src,  # several clips may be cut from one Freesound recording
            "license_url": "https://creativecommons.org/licenses/by-nc/3.0/",
            "license": "CC BY-NC 3.0",
            "attribution": ESC_CITATION + ", Freesound clip " + src,
            "url": ESC_RAW_URL + "/audio/" + clips["filename"],
            "duration_s": 5.0,
            "local_path": "data/audio/noise/esc50/" + clips["filename"],
        }
    )


def read_labels(downloader: Downloader) -> tuple[pd.DataFrame, pd.DataFrame]:
    ff = io.BytesIO(downloader.get_bytes(FF_LABELS_URL))
    esc = io.BytesIO(downloader.get_bytes(f"{ESC_RAW_URL}/meta/esc50.csv"))
    return pd.read_csv(ff), pd.read_csv(esc)


class NoiseFetcher:
    """Brings one clip to disk, whichever source it comes from."""

    def __init__(self, downloader: Downloader) -> None:
        self._downloader = downloader
        self._zip: RemoteZip | None = None
        self._member_of: dict[str, str] = {}
        self._lock = threading.Lock()

    def _open_archive(self) -> RemoteZip:
        """Reads the archive's table of contents once, on the first clip that needs it."""

        def fetch(start: int, end: int) -> bytes:
            return self._downloader.get_range(FF_ZIP_URL, start, end)

        with self._lock:
            if self._zip is None:
                archive = RemoteZip(fetch, self._downloader.remote_size(FF_ZIP_URL))
                for name in archive.names():
                    if match := re.search(r"([^/]+\.wav)$", name):
                        self._member_of[match.group(1)] = name
                self._zip = archive
            return self._zip

    def __call__(self, url: str, dest: Path, expected_sha256: str | None) -> tuple[str, int]:
        if not url.startswith(FF_ZIP_URL):
            result = self._downloader.fetch(url, dest, expected_sha256)
            return result.sha256, result.size_bytes
        if dest.exists() and (expected_sha256 is None or sha256_file(dest) == expected_sha256):
            return sha256_file(dest), dest.stat().st_size
        archive = self._open_archive()
        data = archive.read(self._member_of[url.split("#")[1]])
        actual = hashlib.sha256(data).hexdigest()
        if expected_sha256 and actual != expected_sha256:
            raise DownloadError(f"{dest.name} changed at the source: sha256 differs")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, dest)
        return actual, len(data)


def fetch_all(df: pd.DataFrame, fetcher: Callable[..., tuple[str, int]]) -> pd.DataFrame:
    """Adds sha256 and size_bytes; an existing sha256 column is what the files must match."""
    expected = df["sha256"] if "sha256" in df else pd.Series([None] * len(df), index=df.index)
    jobs = list(zip(df["url"], df["local_path"], expected, strict=True))
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda j: fetcher(j[0], audio_path(j[1]), j[2]), jobs))
    return df.assign(sha256=[r[0] for r in results], size_bytes=[r[1] for r in results])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch negatives (P1-T4)")
    parser.add_argument("--reselect", action="store_true", help="build a new manifest")
    parser.add_argument("--freefield", type=int, default=1200, help="freefield1010 clips")
    parser.add_argument("--esc-per-category", type=int, default=20)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()

    downloader = Downloader(
        load_settings(XenoCantoSettings).xc_user_agent, min_interval_s=0.2, expected_type=""
    )
    fetcher = NoiseFetcher(downloader)
    try:
        if NOISE_MANIFEST.exists() and not args.reselect:
            df = load_noise()
            fetch_all(df, fetcher)  # raises if a clip cannot match the manifest
            logger.info("%d clips match the manifest", len(df))
            return 0
        ff_labels, esc_meta = read_labels(downloader)
        df = pd.concat(
            [
                select_freefield(ff_labels, args.freefield),
                select_esc50(esc_meta, args.esc_per_category),
            ],
            ignore_index=True,
        )
        df = fetch_all(df, fetcher).drop_duplicates("sha256").assign(split=None)
        save_noise(df[NOISE_COLUMNS].sort_values("source_id").reset_index(drop=True))
    finally:
        downloader.close()
    logger.info("%s, %.2f GB", df["source"].value_counts().to_dict(), df["size_bytes"].sum() / 1e9)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
