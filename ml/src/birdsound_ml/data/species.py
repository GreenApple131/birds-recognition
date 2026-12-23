"""Species lists: candidates (ml/configs/species_candidates.yaml) and final (ml/data/species.yaml)."""

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from birdsound_ml.paths import CONFIGS_DIR, DATA_DIR

CANDIDATES_FILE = CONFIGS_DIR / "species_candidates.yaml"
SPECIES_FILE = DATA_DIR / "species.yaml"


class Species(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str
    latin: str
    uk: str
    en: str
    reserve: bool = False

    @field_validator("latin")
    @classmethod
    def _binomial(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Z][a-z]+ [a-z]+", value):
            raise ValueError(f"expected 'Genus species', got {value!r}")
        return value

    @model_validator(mode="after")
    def _code_is_slug_of_latin(self) -> "Species":
        if self.code != self.latin.lower().replace(" ", "_"):
            raise ValueError(f"code {self.code!r} must be the slug of {self.latin!r}")
        return self

    @property
    def xc_query(self) -> str:
        """API v3 query: exact species (quoted, two terms), recorded in Europe."""
        return f'sp:"{self.latin.lower()}" area:europe grp:birds'


def load_candidates(path: Path = CANDIDATES_FILE) -> list[Species]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    species = [Species.model_validate(item) for item in data["species"]]
    codes = [s.code for s in species]
    if len(codes) != len(set(codes)):
        raise ValueError(f"duplicate species codes in {path}")
    return species


def load_species(path: Path = SPECIES_FILE) -> list[Species]:
    """Final list; the position of a species is its index in the model output."""
    return load_candidates(path)
