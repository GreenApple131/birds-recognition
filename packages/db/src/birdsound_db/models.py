"""ORM models: the runtime schema of the service (docs/06-data-model.md).

The schema itself is created by Alembic (``migrations/versions``), never by
``Base.metadata.create_all``: production data has to survive every later change. An
integration test compares the two, so a model edited without a migration fails the build.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    CHAR,
    REAL,
    BigInteger,
    CheckConstraint,
    DateTime,
    Enum,
    ForeignKey,
    Identity,
    Index,
    MetaData,
    SmallInteger,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, CITEXT, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# Explicit names: without them Postgres invents its own, and a later migration that has to
# drop a constraint would have to guess what it is called.
NAMING_CONVENTION = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class AnalysisStatus(StrEnum):
    """States of an analysis (figure 6 in docs/03-architecture.md)."""

    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"

    @property
    def is_final(self) -> bool:
        return self in (AnalysisStatus.DONE, AnalysisStatus.FAILED)


class FeedbackVerdict(StrEnum):
    CORRECT = "correct"
    INCORRECT = "incorrect"
    OTHER_SPECIES = "other_species"


def _pg_enum(enum: type[StrEnum], name: str) -> Enum:
    """Postgres enum holding the values ("queued"), not the Python member names ("QUEUED")."""
    return Enum(enum, name=name, values_callable=lambda members: [m.value for m in members])


class Base(DeclarativeBase):
    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {  # noqa: RUF012 - SQLAlchemy reads it as a plain class attribute
        str: Text,
        float: REAL,
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSONB,
        list[str]: JSONB,
    }


class User(Base):
    """Accounts arrive in v1 (ADR-0009); the table is here so that foreign keys are too."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(CITEXT, unique=True)
    password_hash: Mapped[str]
    is_active: Mapped[bool] = mapped_column(server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Recording(Base):
    """An uploaded file. Random UUID keys: the id is in the URL and must not be guessable."""

    __tablename__ = "recordings"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    # RESTRICT: files leave S3 before rows leave the database, or nobody would find them again
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="RESTRICT"))
    anon_session_id: Mapped[uuid.UUID | None]
    original_filename: Mapped[str]
    storage_key: Mapped[str]
    preview_key: Mapped[str | None]
    content_type: Mapped[str]
    codec: Mapped[str]
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    duration_s: Mapped[float]
    sample_rate: Mapped[int]
    channels: Mapped[int] = mapped_column(SmallInteger)
    sha256: Mapped[str] = mapped_column(CHAR(64))
    peak_dbfs: Mapped[float | None]  # known after decoding, so the worker fills it
    # 0-100, for the player
    waveform: Mapped[list[int] | None] = mapped_column(ARRAY(SmallInteger))
    consent_training: Mapped[bool] = mapped_column(server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    expires_at: Mapped[datetime | None]
    deleted_at: Mapped[datetime | None]

    # "all": the database cascades. Otherwise SQLAlchemy first sets the foreign key of the loaded
    # children to NULL, which the column does not allow.
    analyses: Mapped[list["Analysis"]] = relationship(
        back_populates="recording", passive_deletes="all"
    )

    __table_args__ = (
        CheckConstraint("duration_s > 0", name="duration_positive"),
        CheckConstraint("size_bytes > 0", name="size_positive"),
        # history of a user with cursor pagination
        Index("ix_recordings_history", "user_id", text("created_at DESC"), "id"),
        Index("ix_recordings_anon_session_id", "anon_session_id"),
        # the clean-up task
        Index(
            "ix_recordings_expires_at", "expires_at", postgresql_where=text("deleted_at IS NULL")
        ),
    )


class Species(Base):
    """Reference list, filled by a data migration. ``is_active=false`` keeps old detections."""

    __tablename__ = "species"

    id: Mapped[int] = mapped_column(SmallInteger, Identity(), primary_key=True)
    code: Mapped[str] = mapped_column(unique=True)
    latin_name: Mapped[str] = mapped_column(unique=True)
    name_uk: Mapped[str]
    name_en: Mapped[str]
    # the species cards (P7) fill the rest
    ebird_code: Mapped[str | None]
    description_uk: Mapped[str | None]
    description_source: Mapped[str | None]
    example_source_url: Mapped[str | None]
    example_audio_key: Mapped[str | None]
    example_recordist: Mapped[str | None]
    example_license_name: Mapped[str | None]
    example_license_url: Mapped[str | None]
    is_active: Mapped[bool] = mapped_column(server_default=text("true"))

    @property
    def example_spectrogram_key(self) -> str | None:
        """The picture lies next to the sound, and both are published together."""
        key = self.example_audio_key
        return None if key is None else key.removesuffix(".mp3") + ".png"


class ModelVersion(Base):
    """A registered model package (``audio_core.model_package``)."""

    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Identity(), primary_key=True)
    version: Mapped[str] = mapped_column(unique=True)
    architecture: Mapped[str]
    onnx_key: Mapped[str]
    onnx_sha256: Mapped[str] = mapped_column(CHAR(64))
    config_hash: Mapped[str] = mapped_column(CHAR(64))
    preprocessing_config: Mapped[dict[str, Any]]
    labels: Mapped[list[str]]  # position = index of the model output
    thresholds: Mapped[dict[str, Any]]
    metrics: Mapped[dict[str, Any]]
    mlflow_run_id: Mapped[str | None]
    is_default: Mapped[bool] = mapped_column(server_default=text("false"))
    is_active: Mapped[bool] = mapped_column(server_default=text("true"))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    __table_args__ = (
        # only rows with is_default = true are in the index, and there all values are equal:
        # a second default model is a duplicate key
        Index(
            "uq_model_versions_default",
            "is_default",
            unique=True,
            postgresql_where=text("is_default"),
        ),
        CheckConstraint("is_active OR NOT is_default", name="default_is_active"),
    )


_UNFINISHED = text("status IN ('uploaded', 'queued', 'processing')")


class Analysis(Base):
    """One run of one model over one recording."""

    __tablename__ = "analyses"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    recording_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("recordings.id", ondelete="CASCADE"))
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="RESTRICT")
    )
    status: Mapped[AnalysisStatus] = mapped_column(
        _pg_enum(AnalysisStatus, "analysis_status"), server_default=AnalysisStatus.UPLOADED.value
    )
    progress: Mapped[float] = mapped_column(server_default=text("0"))
    attempts: Mapped[int] = mapped_column(SmallInteger, server_default=text("0"))
    error_code: Mapped[str | None]
    error_message: Mapped[str | None]
    celery_task_id: Mapped[str | None]
    spectrogram_key: Mapped[str | None]
    spectrogram_px_per_s: Mapped[float | None]
    scores_key: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    queued_at: Mapped[datetime | None]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]

    recording: Mapped[Recording] = relationship(back_populates="analyses")
    model_version: Mapped[ModelVersion] = relationship()
    detections: Mapped[list["Detection"]] = relationship(
        back_populates="analysis", passive_deletes="all", order_by="Detection.start_s"
    )

    __table_args__ = (
        CheckConstraint("progress BETWEEN 0 AND 1", name="progress_range"),
        Index("ix_analyses_recording", "recording_id", text("created_at DESC")),
        # the reaper looks only for unfinished analyses, a tiny part of the table
        Index("ix_analyses_unfinished", "status", "created_at", postgresql_where=_UNFINISHED),
        # one run at a time: of two simultaneous requests the second one gets an error here,
        # a check in the code would let both through
        Index(
            "uq_analyses_unfinished",
            "recording_id",
            "model_version_id",
            unique=True,
            postgresql_where=_UNFINISHED,
        ),
        Index("ix_analyses_model_version_id", "model_version_id"),
    )


class Detection(Base):
    """A species heard from ``start_s`` to ``end_s``."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    analysis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"))
    species_id: Mapped[int] = mapped_column(ForeignKey("species.id", ondelete="RESTRICT"))
    start_s: Mapped[float]
    end_s: Mapped[float]
    confidence: Mapped[float]

    analysis: Mapped[Analysis] = relationship(back_populates="detections")
    species: Mapped[Species] = relationship()

    __table_args__ = (
        CheckConstraint("end_s > start_s", name="ends_after_start"),
        CheckConstraint("confidence BETWEEN 0 AND 1", name="confidence_range"),
        Index("ix_detections_analysis_id", "analysis_id"),
        Index("ix_detections_species_id", "species_id"),
    )


def _one_feedback_per(owner: str) -> Index:
    """One verdict per owner and detection; no detection = verdict on the whole analysis.

    ``NULLS NOT DISTINCT``: by default every NULL counts as different, and a user could
    leave any number of verdicts on the whole analysis.
    """
    return Index(
        f"uq_feedback_{owner}",
        "analysis_id",
        "detection_id",
        owner,
        unique=True,
        postgresql_where=text(f"{owner} IS NOT NULL"),
        postgresql_nulls_not_distinct=True,
    )


class Feedback(Base):
    """What a person thinks of a detection, or of the whole analysis."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    analysis_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("analyses.id", ondelete="CASCADE"))
    # CASCADE, not SET NULL: deleting a recording would turn several verdicts into "verdict on
    # the whole analysis" at once, and the unique index below would block the deletion
    detection_id: Mapped[int | None] = mapped_column(
        ForeignKey("detections.id", ondelete="CASCADE")
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    anon_session_id: Mapped[uuid.UUID | None]
    verdict: Mapped[FeedbackVerdict] = mapped_column(_pg_enum(FeedbackVerdict, "feedback_verdict"))
    # with "other_species"; empty = "another bird, I do not know which"
    species_id: Mapped[int | None] = mapped_column(ForeignKey("species.id", ondelete="RESTRICT"))
    comment: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())

    __table_args__ = (
        CheckConstraint(
            "species_id IS NULL OR verdict = 'other_species'", name="species_when_other"
        ),
        Index("ix_feedback_analysis_id", "analysis_id"),
        _one_feedback_per("user_id"),
        _one_feedback_per("anon_session_id"),
    )
