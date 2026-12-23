"""Raw xeno-canto API v3 pages -> one typed table of candidate recordings.

Everything here is a pure function of the cached pages: the table can be rebuilt at any
time without touching the network. The raw JSON stays the source of truth; this table
keeps only what species selection, download, split and attribution need.
"""

import re
from collections.abc import Iterable
from typing import Any

import pandas as pd

SOURCE = "xc"
QUALITIES = ("A", "B", "C", "D", "E")

# Column order of candidates.parquet; dtypes are set explicitly in candidates_frame().
COLUMNS = [
    "source",
    "source_id",
    "xc_id",
    "species_code",
    "scientific_name",
    "ssp",
    "en",
    "status",
    "recordist",
    "quality",
    "vocalization_type",
    "sex",
    "stage",
    "method",
    "country",
    "locality",
    "lat",
    "lon",
    "date",
    "year",
    "month",
    "uploaded",
    "duration_s",
    "sample_rate",
    "license_url",
    "license",
    "allows_derivatives",
    "attribution",
    "url",
    "file_url",
    "file_name",
    "secondary_species",
    "playback_used",
    "animal_seen",
    "automatic",
    "n_annotations",
    "restricted",
]


def parse_duration_s(length: str) -> float | None:
    """``"4:08"`` -> 248.0, ``"1:02:03"`` -> 3723.0; anything else -> None."""
    if not re.fullmatch(r"\d+(:\d{1,2}){1,2}", length.strip()):
        return None
    seconds = 0
    for part in length.strip().split(":"):
        seconds = seconds * 60 + int(part)
    return float(seconds)


def license_name(url: str) -> str | None:
    """``https://creativecommons.org/licenses/by-nc-sa/4.0/`` -> ``"CC BY-NC-SA 4.0"``."""
    match = re.search(r"creativecommons\.org/licenses/([a-z-]+)/([\d.]+)", url)
    if match:
        return f"CC {match.group(1).upper()} {match.group(2)}"
    match = re.search(r"creativecommons\.org/publicdomain/zero/([\d.]+)", url)
    if match:
        return f"CC0 {match.group(1)}"
    return None


def allows_derivatives(license: str | None) -> bool | None:
    """ND licenses forbid showing derived works (cut audio, spectrograms) in the UI."""
    if license is None:
        return None
    return "ND" not in license.split()[1].split("-") if license.startswith("CC ") else True


def attribution(recordist: str, xc_id: int, license: str | None) -> str:
    """Credit line required by every CC license: author, title/source, link, license."""
    return f"{recordist}, XC{xc_id}, https://xeno-canto.org/{xc_id}, {license or 'license unknown'}"


def _text(value: Any) -> str | None:
    """API strings: "" means "not given", null means "not applicable" -> both None here."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _yes_no(value: Any) -> bool | None:
    return {"yes": True, "no": False}.get(str(value).strip().lower())


def _annotation_count(rec: dict[str, Any]) -> int:
    # Documented as an object with "annotations", served (2026-12) as a list of such objects.
    sets = rec.get("annotation-set") or []
    if isinstance(sets, dict):
        sets = [sets]
    return sum(len(s.get("annotations") or []) for s in sets if isinstance(s, dict))


def normalize_recording(rec: dict[str, Any], species_code: str) -> dict[str, Any]:
    xc_id = int(rec["id"])
    date = _text(rec.get("date")) or ""
    year, month = (_int(date[0:4]), _int(date[5:7])) if len(date) >= 7 else (None, None)
    license_url = _text(rec.get("lic")) or ""
    lic = license_name(license_url)
    recordist = _text(rec.get("rec")) or "unknown"
    restricted = "_meta" in rec
    file_url = _text(rec.get("file"))
    return {
        "source": SOURCE,
        "source_id": f"XC{xc_id}",
        "xc_id": xc_id,
        "species_code": species_code,
        "scientific_name": f"{rec.get('gen', '')} {rec.get('sp', '')}".strip(),
        "ssp": _text(rec.get("ssp")),
        "en": _text(rec.get("en")),
        "status": _text(rec.get("status")),
        "recordist": recordist,
        "quality": rec.get("q") if rec.get("q") in QUALITIES else None,  # "no score" -> None
        "vocalization_type": _text(rec.get("type")),
        "sex": _text(rec.get("sex")),
        "stage": _text(rec.get("stage")),
        "method": _text(rec.get("method")),
        "country": _text(rec.get("cnt")),
        "locality": None if restricted else _text(rec.get("loc")),
        "lat": None if restricted else _float(rec.get("lat")),
        "lon": None if restricted else _float(rec.get("lon")),
        "date": date or None,
        "year": year or None,  # "0000-00-00" = unknown
        "month": month or None,
        "uploaded": _text(rec.get("uploaded")),
        "duration_s": parse_duration_s(str(rec.get("length", ""))),
        "sample_rate": _int(rec.get("smp")),
        "license_url": license_url or None,
        "license": lic,
        "allows_derivatives": allows_derivatives(lic),
        "attribution": attribution(recordist, xc_id, lic),
        "url": _text(rec.get("url")),
        "file_url": None if restricted or file_url == "restricted_species" else file_url,
        "file_name": None if restricted else _text(rec.get("file-name")),
        "secondary_species": [s for s in (rec.get("also") or []) if _text(s)],
        "playback_used": _yes_no(rec.get("playback-used")),
        "animal_seen": _yes_no(rec.get("animal-seen")),
        "automatic": _yes_no(rec.get("auto")),
        "n_annotations": _annotation_count(rec),
        "restricted": restricted,
    }


def candidates_frame(pages_by_species: Iterable[tuple[str, list[dict[str, Any]]]]) -> pd.DataFrame:
    """One row per recording and species. Duplicates within a species (a page boundary
    shifted by a new upload between two requests) are dropped, keeping the first."""
    rows = [
        normalize_recording(rec, code)
        for code, pages in pages_by_species
        for page in pages
        for rec in page.get("recordings", [])
    ]
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.drop_duplicates(subset=["species_code", "xc_id"], keep="first").reset_index(drop=True)
    return df.astype(
        {
            "xc_id": "int64",
            "lat": "Float64",
            "lon": "Float64",
            "year": "Int64",
            "month": "Int64",
            "duration_s": "Float64",
            "sample_rate": "Int64",
            "allows_derivatives": "boolean",
            "playback_used": "boolean",
            "animal_seen": "boolean",
            "automatic": "boolean",
            "n_annotations": "int64",
            "restricted": "bool",
        }
    )
