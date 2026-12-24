"""Schema of the service (docs/06-data-model.md).

Revision ID: 0001
Revises:
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# create_type=False: the types are created and dropped explicitly below, because a dropped
# table does not take its enum type with it and the next upgrade would fail
ANALYSIS_STATUS = postgresql.ENUM(
    "uploaded", "queued", "processing", "done", "failed", name="analysis_status", create_type=False
)
FEEDBACK_VERDICT = postgresql.ENUM(
    "correct", "incorrect", "other_species", name="feedback_verdict", create_type=False
)


def _timestamp(name: str, *, now: bool = False) -> sa.Column[object]:
    """``now``: filled by the database, required. Otherwise the column may be empty."""
    default = sa.text("now()") if now else None
    return sa.Column(name, sa.DateTime(timezone=True), server_default=default, nullable=not now)


def _flag(name: str, *, default: bool) -> sa.Column[bool]:
    server_default = sa.text("true" if default else "false")
    return sa.Column(name, sa.Boolean(), server_default=server_default, nullable=False)


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS citext")
    ANALYSIS_STATUS.create(op.get_bind())
    FEEDBACK_VERDICT.create(op.get_bind())

    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("email", postgresql.CITEXT(), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        _flag("is_active", default=True),
        _timestamp("created_at", now=True),
        sa.PrimaryKeyConstraint("id", name="pk_users"),
        sa.UniqueConstraint("email", name="uq_users_email"),
    )

    op.create_table(
        "recordings",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=True),
        sa.Column("anon_session_id", sa.Uuid(), nullable=True),
        sa.Column("original_filename", sa.Text(), nullable=False),
        sa.Column("storage_key", sa.Text(), nullable=False),
        sa.Column("preview_key", sa.Text(), nullable=True),
        sa.Column("content_type", sa.Text(), nullable=False),
        sa.Column("codec", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("duration_s", sa.REAL(), nullable=False),
        sa.Column("sample_rate", sa.Integer(), nullable=False),
        sa.Column("channels", sa.SmallInteger(), nullable=False),
        sa.Column("sha256", sa.CHAR(64), nullable=False),
        sa.Column("peak_dbfs", sa.REAL(), nullable=True),
        _flag("consent_training", default=False),
        _timestamp("created_at", now=True),
        _timestamp("expires_at"),
        _timestamp("deleted_at"),
        sa.PrimaryKeyConstraint("id", name="pk_recordings"),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name="fk_recordings_user_id_users", ondelete="RESTRICT"
        ),
        sa.CheckConstraint("duration_s > 0", name=op.f("ck_recordings_duration_positive")),
        sa.CheckConstraint("size_bytes > 0", name=op.f("ck_recordings_size_positive")),
    )
    op.create_index(
        "ix_recordings_history", "recordings", ["user_id", sa.text("created_at DESC"), "id"]
    )
    op.create_index("ix_recordings_anon_session_id", "recordings", ["anon_session_id"])
    op.create_index(
        "ix_recordings_expires_at",
        "recordings",
        ["expires_at"],
        postgresql_where=sa.text("deleted_at IS NULL"),
    )

    op.create_table(
        "species",
        sa.Column("id", sa.SmallInteger(), sa.Identity(), nullable=False),
        sa.Column("code", sa.Text(), nullable=False),
        sa.Column("latin_name", sa.Text(), nullable=False),
        sa.Column("name_uk", sa.Text(), nullable=False),
        sa.Column("name_en", sa.Text(), nullable=False),
        sa.Column("ebird_code", sa.Text(), nullable=True),
        sa.Column("description_uk", sa.Text(), nullable=True),
        sa.Column("description_source", sa.Text(), nullable=True),
        sa.Column("example_source_url", sa.Text(), nullable=True),
        sa.Column("example_audio_key", sa.Text(), nullable=True),
        sa.Column("example_recordist", sa.Text(), nullable=True),
        sa.Column("example_license_name", sa.Text(), nullable=True),
        sa.Column("example_license_url", sa.Text(), nullable=True),
        _flag("is_active", default=True),
        sa.PrimaryKeyConstraint("id", name="pk_species"),
        sa.UniqueConstraint("code", name="uq_species_code"),
        sa.UniqueConstraint("latin_name", name="uq_species_latin_name"),
    )

    op.create_table(
        "model_versions",
        sa.Column("id", sa.Integer(), sa.Identity(), nullable=False),
        sa.Column("version", sa.Text(), nullable=False),
        sa.Column("architecture", sa.Text(), nullable=False),
        sa.Column("onnx_key", sa.Text(), nullable=False),
        sa.Column("onnx_sha256", sa.CHAR(64), nullable=False),
        sa.Column("config_hash", sa.CHAR(64), nullable=False),
        sa.Column("preprocessing_config", postgresql.JSONB(), nullable=False),
        sa.Column("labels", postgresql.JSONB(), nullable=False),
        sa.Column("thresholds", postgresql.JSONB(), nullable=False),
        sa.Column("metrics", postgresql.JSONB(), nullable=False),
        sa.Column("mlflow_run_id", sa.Text(), nullable=True),
        _flag("is_default", default=False),
        _flag("is_active", default=True),
        _timestamp("created_at", now=True),
        sa.PrimaryKeyConstraint("id", name="pk_model_versions"),
        sa.UniqueConstraint("version", name="uq_model_versions_version"),
        sa.CheckConstraint(
            "is_active OR NOT is_default", name=op.f("ck_model_versions_default_is_active")
        ),
    )
    op.create_index(
        "uq_model_versions_default",
        "model_versions",
        ["is_default"],
        unique=True,
        postgresql_where=sa.text("is_default"),
    )

    op.create_table(
        "analyses",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("recording_id", sa.Uuid(), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("status", ANALYSIS_STATUS, server_default="uploaded", nullable=False),
        sa.Column("progress", sa.REAL(), server_default=sa.text("0"), nullable=False),
        sa.Column("attempts", sa.SmallInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("error_code", sa.Text(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("celery_task_id", sa.Text(), nullable=True),
        sa.Column("spectrogram_key", sa.Text(), nullable=True),
        sa.Column("spectrogram_px_per_s", sa.REAL(), nullable=True),
        sa.Column("scores_key", sa.Text(), nullable=True),
        _timestamp("created_at", now=True),
        _timestamp("queued_at"),
        _timestamp("started_at"),
        _timestamp("finished_at"),
        sa.PrimaryKeyConstraint("id", name="pk_analyses"),
        sa.ForeignKeyConstraint(
            ["recording_id"],
            ["recordings.id"],
            name="fk_analyses_recording_id_recordings",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            name="fk_analyses_model_version_id_model_versions",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint("progress BETWEEN 0 AND 1", name=op.f("ck_analyses_progress_range")),
    )
    op.create_index(
        "ix_analyses_recording", "analyses", ["recording_id", sa.text("created_at DESC")]
    )
    unfinished = sa.text("status IN ('uploaded', 'queued', 'processing')")
    op.create_index(
        "ix_analyses_unfinished", "analyses", ["status", "created_at"], postgresql_where=unfinished
    )
    op.create_index(
        "uq_analyses_unfinished",
        "analyses",
        ["recording_id", "model_version_id"],
        unique=True,
        postgresql_where=unfinished,
    )
    op.create_index("ix_analyses_model_version_id", "analyses", ["model_version_id"])

    op.create_table(
        "detections",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("analysis_id", sa.Uuid(), nullable=False),
        sa.Column("species_id", sa.SmallInteger(), nullable=False),
        sa.Column("start_s", sa.REAL(), nullable=False),
        sa.Column("end_s", sa.REAL(), nullable=False),
        sa.Column("confidence", sa.REAL(), nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_detections"),
        sa.ForeignKeyConstraint(
            ["analysis_id"],
            ["analyses.id"],
            name="fk_detections_analysis_id_analyses",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["species_id"],
            ["species.id"],
            name="fk_detections_species_id_species",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint("end_s > start_s", name=op.f("ck_detections_ends_after_start")),
        sa.CheckConstraint(
            "confidence BETWEEN 0 AND 1", name=op.f("ck_detections_confidence_range")
        ),
    )
    op.create_index("ix_detections_analysis_id", "detections", ["analysis_id"])
    op.create_index("ix_detections_species_id", "detections", ["species_id"])

    op.create_table(
        "feedback",
        sa.Column("id", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("analysis_id", sa.Uuid(), nullable=False),
        sa.Column("detection_id", sa.BigInteger(), nullable=True),
        sa.Column("user_id", sa.Uuid(), nullable=True),
        sa.Column("anon_session_id", sa.Uuid(), nullable=True),
        sa.Column("verdict", FEEDBACK_VERDICT, nullable=False),
        sa.Column("species_id", sa.SmallInteger(), nullable=True),
        sa.Column("comment", sa.Text(), nullable=True),
        _timestamp("created_at", now=True),
        _timestamp("updated_at", now=True),
        sa.PrimaryKeyConstraint("id", name="pk_feedback"),
        sa.ForeignKeyConstraint(
            ["analysis_id"],
            ["analyses.id"],
            name="fk_feedback_analysis_id_analyses",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["detection_id"],
            ["detections.id"],
            name="fk_feedback_detection_id_detections",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name="fk_feedback_user_id_users", ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["species_id"],
            ["species.id"],
            name="fk_feedback_species_id_species",
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "species_id IS NULL OR verdict = 'other_species'",
            name=op.f("ck_feedback_species_when_other"),
        ),
    )
    op.create_index("ix_feedback_analysis_id", "feedback", ["analysis_id"])
    for owner in ("user_id", "anon_session_id"):
        op.create_index(
            f"uq_feedback_{owner}",
            "feedback",
            ["analysis_id", "detection_id", owner],
            unique=True,
            postgresql_where=sa.text(f"{owner} IS NOT NULL"),
            postgresql_nulls_not_distinct=True,
        )


def downgrade() -> None:
    for table in (
        "feedback",
        "detections",
        "analyses",
        "model_versions",
        "species",
        "recordings",
        "users",
    ):
        op.drop_table(table)
    FEEDBACK_VERDICT.drop(op.get_bind())
    ANALYSIS_STATUS.drop(op.get_bind())
    op.execute("DROP EXTENSION IF EXISTS citext")
