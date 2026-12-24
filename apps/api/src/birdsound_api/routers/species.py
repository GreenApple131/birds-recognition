"""``/api/v1/species``: the birds that the model knows."""

from fastapi import APIRouter, Depends, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from birdsound_api.errors import not_found
from birdsound_api.rate_limit import limit_requests
from birdsound_api.schemas import ExampleRecordingOut, SpeciesDetailOut, SpeciesOut
from birdsound_api.services import DbDep, ServicesDep
from birdsound_common.storage import ObjectStorage
from birdsound_db.models import Species

EXAMPLE_TTL_S = 24 * 3600  # public files, and a page may stay open for a long time

router = APIRouter(
    prefix="/api/v1/species", tags=["species"], dependencies=[Depends(limit_requests)]
)


@router.get("")
def list_species(response: Response, db: DbDep) -> list[SpeciesOut]:
    response.headers["Cache-Control"] = "max-age=3600"
    return [SpeciesOut.model_validate(species) for species in active_species(db)]


@router.get("/{code}")
def get_species(code: str, db: DbDep, services: ServicesDep) -> SpeciesDetailOut:
    return species_detail(db, services.media, code)


def active_species(db: Session) -> list[Species]:
    return list(db.scalars(select(Species).where(Species.is_active).order_by(Species.name_uk)))


def species_detail(db: Session, media: ObjectStorage, code: str) -> SpeciesDetailOut:
    species = db.scalars(select(Species).where(Species.code == code)).one_or_none()
    if species is None:
        raise not_found("Species")
    detail = SpeciesDetailOut.model_validate(species)
    return detail.model_copy(update={"example": _example(species, media)})


def _example(species: Species, media: ObjectStorage) -> ExampleRecordingOut | None:
    """All or nothing: a recording with an incomplete attribution is not shown."""
    match species:
        case Species(
            example_audio_key=str(key),
            example_source_url=str(source),
            example_recordist=str(recordist),
            example_license_name=str(license_name),
            example_license_url=str(license_url),
        ):
            return ExampleRecordingOut(
                source_url=source,
                audio_url=media.presign_get(key, ttl_s=EXAMPLE_TTL_S),
                recordist=recordist,
                license_name=license_name,
                license_url=license_url,
            )
    return None
