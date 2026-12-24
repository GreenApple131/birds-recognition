"""Request and response bodies (docs/05-api-spec.md)."""

from datetime import datetime
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from birdsound_db.models import Analysis, AnalysisStatus, FeedbackVerdict


class RecordingOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    original_filename: str
    content_type: str
    size_bytes: int
    duration_s: float
    sample_rate: int
    channels: int
    sha256: str
    created_at: datetime


class RecordingCreated(RecordingOut):
    analysis_id: UUID | None = None  # with auto_analyze=true


class AnalysisCreate(BaseModel):
    model_version: str | None = None  # None: the default model


class AnalysisErrorOut(BaseModel):
    code: str
    message: str


class DetectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    start_s: float
    end_s: float
    confidence: float


class SpeciesResultOut(BaseModel):
    code: str
    name_uk: str
    name_en: str
    latin_name: str
    max_confidence: float
    confidence_level: Literal["high", "medium", "low"]
    total_duration_s: float
    detections: list[DetectionOut]  # by start_s


class AnalysisResultOut(BaseModel):
    duration_s: float
    window_s: float
    hop_s: float
    species: list[SpeciesResultOut]  # the most confident first; empty: no birds


class FeedbackCreate(BaseModel):
    detection_id: int | None = None  # None: about the whole analysis, e.g. a missed bird
    verdict: FeedbackVerdict
    species_code: str | None = None  # with "other_species"; "unknown" is allowed
    comment: str | None = Field(default=None, max_length=500)


class FeedbackOut(FeedbackCreate):
    id: int
    created_at: datetime


class AccountOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: str
    csrf_token: str  # send it as X-CSRF-Token with every request that changes something


class AnalysisListItem(BaseModel):
    id: UUID
    recording_id: UUID
    original_filename: str
    duration_s: float
    status: AnalysisStatus
    top_species: list[str]  # up to 3 codes, the most confident first
    created_at: datetime


class HistoryOut(BaseModel):
    items: list[AnalysisListItem]
    next_cursor: str | None


class SpeciesOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    code: str
    latin_name: str
    name_uk: str
    name_en: str


class ExampleRecordingOut(BaseModel):
    """Somebody's recording: it must not be shown without its author, source and license."""

    source_url: str
    audio_url: str
    recordist: str
    license_name: str
    license_url: str


class SpeciesDetailOut(SpeciesOut):
    description_uk: str | None
    description_source: str | None
    example: ExampleRecordingOut | None = None


class SpectrogramOut(BaseModel):
    url: str
    px_per_second: float


class AnalysisOut(BaseModel):
    id: UUID
    recording_id: UUID
    status: AnalysisStatus
    progress: float
    model_version: str
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error: AnalysisErrorOut | None
    result: AnalysisResultOut | None = None  # with status "done"
    spectrogram: SpectrogramOut | None = None

    @classmethod
    def of(cls, analysis: Analysis, result: AnalysisResultOut | None = None) -> Self:
        error = None
        if analysis.error_code is not None:
            error = AnalysisErrorOut(code=analysis.error_code, message=analysis.error_message or "")
        spectrogram = None
        if analysis.spectrogram_key is not None and analysis.spectrogram_px_per_s is not None:
            spectrogram = SpectrogramOut(
                url=f"/api/v1/analyses/{analysis.id}/spectrogram",
                px_per_second=analysis.spectrogram_px_per_s,
            )
        return cls(
            id=analysis.id,
            recording_id=analysis.recording_id,
            status=analysis.status,
            progress=analysis.progress,
            model_version=analysis.model_version.version,
            created_at=analysis.created_at,
            started_at=analysis.started_at,
            finished_at=analysis.finished_at,
            error=error,
            result=result,
            spectrogram=spectrogram,
        )
