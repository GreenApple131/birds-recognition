"""Schemas of ml/data/manifests/*.parquet: the committed, versioned dataset lists.

Audio never goes to git; the manifest does. Rows carry the SHA-256 of every file, so the
same manifest always means the same bytes (docs/04-ml-design.md#метадані-та-маніфест).
"""

from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from birdsound_ml.paths import MANIFESTS_DIR, ML_ROOT

RECORDINGS_MANIFEST = MANIFESTS_DIR / "recordings.parquet"
NOISE_MANIFEST = MANIFESTS_DIR / "noise.parquet"

Split = Literal["train", "val", "test"]


class ManifestError(Exception):
    """The manifest violates its schema."""


class RecordingRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Literal["xc"]
    source_id: str = Field(pattern=r"^XC\d+$")
    species_code: str = Field(pattern=r"^[a-z]+_[a-z]+$")
    secondary_species: list[str]  # Latin names of background species
    recordist: str = Field(min_length=1)  # split group
    quality: Literal["A", "B"]
    vocalization_type: str | None
    country: str | None
    lat: float | None
    lon: float | None
    date: str | None
    license_url: str = Field(min_length=1)
    license: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    url: str = Field(min_length=1)
    file_url: str = Field(pattern=r"^https://xeno-canto\.org/\d+/download$")
    duration_s: float = Field(gt=0)
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    # Relative to ml/. The pattern keeps an edited manifest from naming files elsewhere.
    local_path: str = Field(pattern=r"^data/audio/xc/[a-z]+_[a-z]+/XC\d+\.mp3$")
    split: Split | None = None


COLUMNS = list(RecordingRow.model_fields)


class NoiseRow(BaseModel):
    """ml/data/manifests/noise.parquet: clips without birds (P1-T4)."""

    model_config = ConfigDict(extra="forbid")

    source: Literal["ff1010bird", "esc50"]
    source_id: str = Field(pattern=r"^(FF|ESC)[A-Za-z0-9-]+$")  # becomes a file name
    category: str | None  # ESC-50 class; freefield1010 clips have none
    group: str = Field(min_length=1)  # split group: clips cut from one original stay together
    license_url: str = Field(min_length=1)
    license: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    url: str = Field(pattern=r"^https://(archive\.org|raw\.githubusercontent\.com)/")
    duration_s: float = Field(gt=0)
    size_bytes: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    local_path: str = Field(pattern=r"^data/audio/noise/(ff1010bird|esc50)/[A-Za-z0-9-]+\.wav$")
    split: Split | None = None


NOISE_COLUMNS = list(NoiseRow.model_fields)


def validate_manifest(df: pd.DataFrame, model: type[BaseModel] = RecordingRow) -> pd.DataFrame:
    """Raise ManifestError on the first schema problem, else return ``df`` unchanged."""
    columns = list(model.model_fields)
    if list(df.columns) != columns:
        raise ManifestError(f"columns differ: {sorted(set(df.columns) ^ set(columns)) or 'order'}")
    for key in ("source_id", "sha256"):
        duplicated = df.loc[df[key].duplicated(), key]
        if len(duplicated):
            raise ManifestError(f"duplicate {key}: {duplicated.iloc[0]}")
    for row in df.to_dict("records"):
        clean = {
            str(k): list(v) if k == "secondary_species" else (None if pd.isna(v) else v)
            for k, v in row.items()
        }
        try:
            model.model_validate(clean)
        except ValidationError as e:
            raise ManifestError(f"{row.get('source_id')}: {e}") from None
    return df


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Stronger than the default: the file is committed, and git keeps every version of it
    df.to_parquet(path, index=False, compression="zstd", compression_level=19)


def load_recordings(path: Path = RECORDINGS_MANIFEST) -> pd.DataFrame:
    return validate_manifest(pd.read_parquet(path))


def save_recordings(df: pd.DataFrame, path: Path = RECORDINGS_MANIFEST) -> None:
    _write(validate_manifest(df), path)


def load_noise(path: Path = NOISE_MANIFEST) -> pd.DataFrame:
    return validate_manifest(pd.read_parquet(path), NoiseRow)


def save_noise(df: pd.DataFrame, path: Path = NOISE_MANIFEST) -> None:
    _write(validate_manifest(df, NoiseRow), path)


def audio_path(local_path: str) -> Path:
    return ML_ROOT / local_path
