"""Fetch xeno-canto metadata of the candidate species (P1-T1).

    uv run python -m birdsound_ml.data.fetch_metadata                 # all candidates
    uv run python -m birdsound_ml.data.fetch_metadata --species parus_major
    uv run python -m birdsound_ml.data.fetch_metadata --offline       # rebuild from cache only
    uv run python -m birdsound_ml.data.fetch_metadata --refresh       # re-download everything

Raw pages go to ml/data/raw/xc/<species>/<query hash>/ and are reused on every later run
(a fully cached run makes no HTTP requests). The normalized table goes to
ml/data/interim/candidates.parquet. Needs XC_API_KEY in .env (see .env.example).
"""

import argparse
import logging
from pathlib import Path

import pandas as pd

from birdsound_common.settings import load_settings
from birdsound_ml.data.species import load_candidates
from birdsound_ml.data.xc_client import (
    PER_PAGE_MAX,
    PageCache,
    XenoCantoClient,
    fetch_all_pages,
    quiet_http_logs,
)
from birdsound_ml.data.xc_normalize import candidates_frame
from birdsound_ml.paths import INTERIM_DIR, RAW_DIR
from birdsound_ml.settings import XenoCantoSettings

RAW_XC_DIR = RAW_DIR / "xc"
CANDIDATES_PATH = INTERIM_DIR / "candidates.parquet"

logger = logging.getLogger("birdsound_ml.fetch_metadata")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Per species: all recordings, and the A/B ones the selection criteria count."""
    ab = df[df["quality"].isin(["A", "B"])]
    summary = pd.DataFrame(
        {
            "recordings": df.groupby("species_code").size(),
            "ab": ab.groupby("species_code").size(),
            "ab_recordists": ab.groupby("species_code")["recordist"].nunique(),
            "ab_minutes": ab.groupby("species_code")["duration_s"].sum() / 60,
        }
    )
    return summary.fillna(0).astype({"ab": "int64", "ab_recordists": "int64"}).round(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--species", nargs="+", metavar="CODE", help="subset of species codes")
    parser.add_argument("--per-page", type=int, default=PER_PAGE_MAX)
    parser.add_argument("--min-interval", type=float, default=1.0, help="seconds between requests")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--refresh", action="store_true", help="ignore and replace the cache")
    group.add_argument("--offline", action="store_true", help="use the cache only, no HTTP")
    parser.add_argument("--out", type=Path, default=CANDIDATES_PATH)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()

    species = load_candidates()
    if args.species:
        unknown = set(args.species) - {s.code for s in species}
        if unknown:
            parser.error(f"unknown species codes: {', '.join(sorted(unknown))}")
        species = [s for s in species if s.code in args.species]

    client = None
    if not args.offline:
        settings = load_settings(XenoCantoSettings)
        client = XenoCantoClient(
            settings.xc_api_key.get_secret_value(),
            settings.xc_user_agent,
            min_interval_s=args.min_interval,
        )

    pages_by_species = []
    total_requests = 0
    try:
        for sp in species:
            cache = PageCache(RAW_XC_DIR / sp.code, sp.xc_query, args.per_page)
            result = fetch_all_pages(client, cache, refresh=args.refresh)
            total_requests += result.requests_made
            reported = int(result.pages[0]["numRecordings"])
            logger.info(
                "%-24s %5d recordings, %3d pages, %3d HTTP requests",
                sp.code,
                reported,
                len(result.pages),
                result.requests_made,
            )
            pages_by_species.append((sp.code, result.pages))
    finally:
        if client:
            client.close()

    df = candidates_frame(pages_by_species)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    logger.info(
        "wrote %d rows to %s (%d HTTP requests in total)", len(df), args.out, total_requests
    )

    summary = summarize(df).reindex([s.code for s in species], fill_value=0)
    summary.insert(0, "reserve", [s.reserve for s in species])
    print(summary.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
