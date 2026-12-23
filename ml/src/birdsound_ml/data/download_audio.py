"""Select, download and pin the xeno-canto recordings of the dataset (P1-T3).

    uv run python -m birdsound_ml.data.download_audio             # sync audio to the manifest
    uv run python -m birdsound_ml.data.download_audio --reselect  # new selection -> new manifest

If ml/data/manifests/recordings.parquet exists, the default run downloads exactly the files
it lists and checks their SHA-256: this is how another machine reproduces the dataset.
Without a manifest (or with --reselect) recordings are selected from candidates.parquet.
"""

import argparse
import hashlib
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from birdsound_common.settings import load_settings
from birdsound_ml.data.downloader import DiskFullError, Downloaded, Downloader, DownloadError
from birdsound_ml.data.fetch_metadata import CANDIDATES_PATH
from birdsound_ml.data.manifest import (
    COLUMNS,
    RECORDINGS_MANIFEST,
    audio_path,
    load_recordings,
    save_recordings,
)
from birdsound_ml.data.select_species import usable
from birdsound_ml.data.species import load_species
from birdsound_ml.data.xc_client import quiet_http_logs
from birdsound_ml.paths import INTERIM_DIR
from birdsound_ml.settings import XenoCantoSettings

LEDGER_PATH = INTERIM_DIR / "downloads.jsonl"
MAX_PARALLEL = 2  # politeness limit from the plan, not a tuning knob

logger = logging.getLogger("birdsound_ml.download_audio")


def ranked_candidates(
    df: pd.DataFrame,
    *,
    min_s: float = 3.0,
    max_s: float = 300.0,
    per_author: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """Eligible recordings of each species in download order (take the first N of a species).

    Order = round robin over authors: everybody's best recording first, then everybody's
    second one, ... so N recordings come from as many different authors as possible.
    Ties are broken by a seeded hash of the id: deterministic, but not "newest first".
    """
    # MP3 only: 80 % of the pool, ~10x smaller than WAV, and one container for all species
    # (78 % of Hooded Crow files are WAV vs 10-26 % elsewhere: the format would hint the class).
    ok = usable(df)
    ok = ok[
        ok["duration_s"].between(min_s, max_s)
        & (ok["method"] == "field recording")
        & ok["file_name"].str.lower().str.endswith(".mp3")
    ].copy()
    ok["_tie"] = [
        hashlib.sha256(f"{seed}:{source_id}".encode()).hexdigest() for source_id in ok["source_id"]
    ]
    ok["_author"] = author_key(ok["recordist"])
    ok = ok.sort_values(["species_code", "_author", "quality", "_tie"])
    ok["_rank"] = ok.groupby(["species_code", "_author"]).cumcount()
    ok = ok[ok["_rank"] < per_author]
    ok = ok.sort_values(["species_code", "_rank", "_tie"]).reset_index(drop=True)
    return ok.drop(columns=["_tie", "_author", "_rank"])


def author_key(recordist: pd.Series) -> pd.Series:
    """Same person, different typing ("Jan  Kowalski" / "jan kowalski") -> one key."""
    return recordist.str.split().str.join(" ").str.casefold()


class Ledger:
    """SHA-256 of finished downloads, so an interrupted run can verify and skip them."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self.sha256: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                self.sha256[entry["source_id"]] = entry["sha256"]

    def record(self, source_id: str, sha256: str) -> None:
        self.sha256[source_id] = sha256
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"source_id": source_id, "sha256": sha256}) + "\n")


def local_path(species_code: str, source_id: str) -> str:
    return f"data/audio/xc/{species_code}/{source_id}.mp3"


def download_species(
    ranked: pd.DataFrame, limit: int, downloader: Downloader, ledger: Ledger
) -> pd.DataFrame:
    """The first ``limit`` recordings that download fine; a failed one is replaced by the next."""
    done: list[dict[str, object]] = []
    hashes: set[str] = set()
    queue: list[dict[str, object]] = [
        {str(k): v for k, v in row.items()} for row in ranked.to_dict("records")
    ]

    def fetch(row: dict[str, object]) -> Downloaded | None:
        source_id = str(row["source_id"])
        dest = audio_path(local_path(str(row["species_code"]), source_id))
        try:
            return downloader.fetch(str(row["file_url"]), dest, ledger.sha256.get(source_id))
        except DownloadError as e:
            logger.warning("skipped: %s", e)
            return None

    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        while queue and len(done) < limit:
            batch, queue = queue[: limit - len(done)], queue[limit - len(done) :]
            for row, result in zip(batch, pool.map(fetch, batch), strict=True):
                if result is None:
                    continue
                source_id = str(row["source_id"])
                if result.fetched:
                    ledger.record(source_id, result.sha256)
                if result.sha256 in hashes:
                    logger.warning("skipped: %s is a byte-for-byte duplicate", source_id)
                    continue
                hashes.add(result.sha256)
                done.append(
                    row
                    | {
                        "sha256": result.sha256,
                        "size_bytes": result.size_bytes,
                        "local_path": local_path(str(row["species_code"]), source_id),
                        "split": None,
                    }
                )
    return pd.DataFrame(done, columns=COLUMNS)


def build(downloader: Downloader, limit: int) -> pd.DataFrame:
    ranked = ranked_candidates(pd.read_parquet(CANDIDATES_PATH))
    ledger = Ledger(LEDGER_PATH)
    parts = []
    for species in load_species():
        part = download_species(
            ranked[ranked["species_code"] == species.code], limit, downloader, ledger
        )
        logger.info(
            "%-24s %3d files, %3d authors, %4.0f MB",
            species.code,
            len(part),
            part["recordist"].nunique(),
            part["size_bytes"].sum() / 1e6,
        )
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    # one recording listed under two species would put the same audio into two classes
    df = df[~df["source_id"].duplicated(keep=False) & ~df["sha256"].duplicated(keep=False)]
    return df.sort_values(["species_code", "source_id"]).reset_index(drop=True)


def sync(df: pd.DataFrame, downloader: Downloader) -> int:
    """Make local audio match the manifest; returns the number of files that cannot match."""

    def fetch(row: tuple[str, str, str, str]) -> bool:
        source_id, url, path, sha256 = row
        try:
            result = downloader.fetch(url, audio_path(path), sha256)
        except DownloadError as e:
            logger.error("%s", e)
            return False
        if result.sha256 != sha256:
            logger.error("%s changed at the source: sha256 differs from the manifest", source_id)
            return False
        return True

    rows = list(zip(df["source_id"], df["file_url"], df["local_path"], df["sha256"], strict=True))
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        return sum(not ok for ok in pool.map(fetch, rows))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the dataset audio (P1-T3)")
    parser.add_argument("--reselect", action="store_true", help="build a new manifest")
    parser.add_argument("--limit", type=int, default=200, help="recordings per species")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()

    downloader = Downloader(load_settings(XenoCantoSettings).xc_user_agent)
    try:
        if RECORDINGS_MANIFEST.exists() and not args.reselect:
            df = load_recordings()
            failed = sync(df, downloader)
        else:
            df = build(downloader, args.limit)
            save_recordings(df)
            failed = 0
    except DiskFullError as e:
        logger.error("stopped: %s; free some space and run again (it resumes)", e)
        return 1
    finally:
        downloader.close()
    logger.info(
        "%d recordings, %.1f GB, %d HTTP requests, %d failed",
        len(df),
        df["size_bytes"].sum() / 1e9,
        downloader.requests_made,
        failed,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
