"""Starting an analysis and putting its result together."""

import uuid
from typing import Literal

from celery import Celery
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from structlog.contextvars import get_contextvars

from birdsound_api.errors import ApiError
from birdsound_api.schemas import AnalysisResultOut, DetectionOut, SpeciesResultOut
from birdsound_api.settings import ApiSettings
from birdsound_db.analyses import ANALYZE_TASK, find_model
from birdsound_db.models import Analysis, AnalysisStatus, Detection, ModelVersion, Species


class TaskQueue:
    """Sends tasks to the worker. A Celery app without tasks: only names cross the border."""

    def __init__(self, settings: ApiSettings) -> None:
        self._celery = Celery("birdsound-api", broker=str(settings.redis_url))
        self._celery.conf.update(
            task_ignore_result=True,
            # a request must not hang on a dead broker: fail fast, the reaper will publish later
            broker_transport_options={"socket_connect_timeout": 2, "socket_timeout": 2},
            broker_connection_timeout=2,
        )

    def send_analysis(self, analysis_id: uuid.UUID) -> None:
        """The request id goes along, so one search finds the lines of both services."""
        headers = {"request_id": get_contextvars().get("request_id")}
        self._celery.send_task(ANALYZE_TASK, args=[str(analysis_id)], headers=headers, retry=False)

    def close(self) -> None:
        self._celery.close()


def require_model(db: Session, version: str | None = None) -> ModelVersion:
    model = find_model(db, version)
    if model is not None:
        return model
    if version is None:  # nothing the client could do about it
        raise ApiError(503, "not_ready", "No model is available yet", headers={"Retry-After": "60"})
    raise ApiError(
        422, "unknown_model_version", "Unknown model version", f"No active model {version!r}."
    )


def new_analysis(db: Session, recording_id: uuid.UUID, model: ModelVersion) -> Analysis:
    """Add the row; the caller commits and then calls ``enqueue``."""
    version = model.version  # a failed flush leaves objects of the session unreadable
    analysis = Analysis(
        id=uuid.uuid4(),
        recording_id=recording_id,
        model_version=model,
        status=AnalysisStatus.UPLOADED,
    )
    db.add(analysis)
    try:
        db.flush()
    except IntegrityError as error:
        if "uq_analyses_unfinished" not in str(error.orig):
            raise
        raise ApiError(
            409,
            "analysis_in_progress",
            "This recording is already being analysed",
            f"Wait until the analysis by {version} ends.",
        ) from error
    return analysis


def result_of(db: Session, analysis: Analysis) -> AnalysisResultOut | None:
    """Detections grouped by species; ``None`` until the analysis is done."""
    if analysis.status is not AnalysisStatus.DONE:
        return None
    by_species: dict[int, list[DetectionOut]] = {}
    for detection in analysis.detections:  # sorted by start
        found = DetectionOut.model_validate(detection)
        by_species.setdefault(detection.species_id, []).append(found)
    top = func.max(Detection.confidence).label("top")
    total = func.sum(Detection.end_s - Detection.start_s).label("total")
    summary = db.execute(
        select(Species, top, total)
        .join(Detection, Detection.species_id == Species.id)
        .where(Detection.analysis_id == analysis.id)
        .group_by(Species.id)
        .order_by(top.desc(), Species.code)
    )
    preprocessing = analysis.model_version.preprocessing_config
    return AnalysisResultOut(
        duration_s=analysis.recording.duration_s,
        window_s=preprocessing["window_s"],
        hop_s=preprocessing["hop_s"],
        species=[
            SpeciesResultOut(
                code=species.code,
                name_uk=species.name_uk,
                name_en=species.name_en,
                latin_name=species.latin_name,
                max_confidence=confidence,
                confidence_level=confidence_level(confidence),
                total_duration_s=duration,
                detections=by_species[species.id],
            )
            for species, confidence, duration in summary
        ],
    )


def confidence_level(confidence: float) -> Literal["high", "medium", "low"]:
    """In words, because "0.62" says little to a person (docs/02-functional-spec.md, F3)."""
    if confidence >= 0.8:
        return "high"
    return "medium" if confidence >= 0.5 else "low"
