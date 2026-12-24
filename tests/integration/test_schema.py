"""P6-T1: migrations on a real Postgres. Needs only the postgres service of the compose stack.

Everything happens in a throw-away database next to the application's own.
"""

import uuid
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from sqlalchemy import URL, Engine, create_engine, func, inspect, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.orm import Session

from birdsound_common.settings import PostgresSettings, load_settings
from birdsound_db.connection import make_engine
from birdsound_db.migrate import alembic_config
from birdsound_db.models import (
    Analysis,
    AnalysisStatus,
    Base,
    Detection,
    Feedback,
    FeedbackVerdict,
    ModelVersion,
    Recording,
    Species,
    User,
)

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def config(empty_database: URL) -> Config:
    return alembic_config(empty_database)


@pytest.fixture(scope="module")
def engine(empty_database: URL, config: Config) -> Iterator[Engine]:
    """Up, down to nothing and up again: a downgrade that forgets an enum breaks the second up."""
    engine = create_engine(empty_database)
    command.upgrade(config, "head")
    command.downgrade(config, "base")
    assert set(inspect(engine).get_table_names()) == {"alembic_version"}
    assert inspect(engine).get_enums() == []  # type: ignore[attr-defined]
    command.upgrade(config, "head")
    yield engine
    engine.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    """A session whose changes are rolled back, so tests do not see each other's rows."""
    with Session(engine) as session:
        yield session
        session.rollback()


def _recording(**overrides: object) -> Recording:
    values: dict[str, object] = {
        "original_filename": "ліс.mp3",
        "storage_key": "recordings/x/original.mp3",
        "content_type": "audio/mpeg",
        "codec": "mp3",
        "size_bytes": 1000,
        "duration_s": 12.5,
        "sample_rate": 44_100,
        "channels": 1,
        "sha256": "0" * 64,
    }
    return Recording(**(values | overrides))


def _model(version: str, **overrides: object) -> ModelVersion:
    values: dict[str, object] = {
        "version": version,
        "architecture": "birdcnn",
        "onnx_key": f"models/{version}/model.onnx",
        "onnx_sha256": "1" * 64,
        "config_hash": "2" * 64,
        "preprocessing_config": {"sample_rate": 32_000},
        "labels": ["parus_major"],
        "thresholds": {"parus_major": 0.5},
        "metrics": {},
    }
    return ModelVersion(**(values | overrides))


@pytest.fixture
def analysis(session: Session) -> Analysis:
    """An analysis with two detections."""
    species = session.scalars(select(Species).order_by(Species.id).limit(2)).all()
    analysis = Analysis(recording=_recording(), model_version=_model("birdcnn-test"))
    analysis.detections = [
        Detection(species=bird, start_s=float(i), end_s=i + 5.0, confidence=0.9)
        for i, bird in enumerate(species)
    ]
    session.add(analysis)
    session.flush()
    return analysis


def test_migrations_and_models_describe_the_same_schema(engine: Engine) -> None:
    with engine.connect() as connection:
        context = MigrationContext.configure(connection, opts={"compare_server_default": True})
        assert compare_metadata(context, Base.metadata) == []


def test_species_are_in_place(session: Session) -> None:
    assert session.scalar(select(func.count()).select_from(Species)) == 15
    tit = session.scalars(select(Species).where(Species.code == "parus_major")).one()
    assert (tit.name_uk, tit.is_active) == ("Велика синиця", True)


def test_partial_indexes_have_their_conditions(session: Session) -> None:
    """compare_metadata ignores the WHERE of an index, so look at the definitions."""
    rows = session.execute(
        text("SELECT indexname, indexdef FROM pg_indexes WHERE indexdef LIKE '%WHERE%'")
    )
    definitions = {row.indexname: row.indexdef for row in rows}

    assert set(definitions) == {
        "ix_recordings_expires_at",
        "ix_analyses_unfinished",
        "uq_analyses_unfinished",
        "uq_model_versions_default",
        "uq_feedback_user_id",
        "uq_feedback_anon_session_id",
    }
    assert "(deleted_at IS NULL)" in definitions["ix_recordings_expires_at"]
    for status in AnalysisStatus:
        assert (f"'{status}'" in definitions["ix_analyses_unfinished"]) is not status.is_final
    assert "NULLS NOT DISTINCT" in definitions["uq_feedback_user_id"]


def test_new_analysis_starts_as_uploaded(session: Session, analysis: Analysis) -> None:
    session.refresh(analysis)

    assert analysis.status is AnalysisStatus.UPLOADED
    assert (analysis.progress, analysis.attempts) == (0.0, 0)
    assert analysis.created_at.tzinfo is not None


def test_one_unfinished_analysis_per_model(session: Session, analysis: Analysis) -> None:
    again = {"recording": analysis.recording, "model_version": analysis.model_version}
    analysis.status = AnalysisStatus.FAILED
    session.add(Analysis(**again))
    session.flush()  # the previous one is over

    session.add(Analysis(**again))
    with pytest.raises(IntegrityError, match="uq_analyses_unfinished"):
        session.flush()


def test_errors_do_not_show_the_data() -> None:
    engine = make_engine(load_settings(PostgresSettings))
    with engine.connect() as connection, pytest.raises(DBAPIError) as error:
        connection.execute(text("SELECT CAST(:name AS integer)"), {"name": "my garden.mp3"})
    engine.dispose()
    assert "parameters hidden" in str(error.value)


def test_only_one_default_model(session: Session) -> None:
    session.add_all([_model("a", is_default=True), _model("b"), _model("c")])
    session.flush()  # any number of non-default ones

    session.add(_model("d", is_default=True))
    with pytest.raises(IntegrityError, match="uq_model_versions_default"):
        session.flush()


def test_email_ignores_case(session: Session) -> None:
    session.add(User(email="Bird@example.com", password_hash="x"))
    session.flush()

    session.add(User(email="bird@EXAMPLE.com", password_hash="x"))
    with pytest.raises(IntegrityError, match="uq_users_email"):
        session.flush()


def test_one_verdict_on_the_whole_analysis(session: Session, analysis: Analysis) -> None:
    """NULL detection_id twice: a plain unique index would accept both."""
    visitor = uuid.uuid4()
    for _ in range(2):
        session.add(
            Feedback(
                analysis_id=analysis.id, anon_session_id=visitor, verdict=FeedbackVerdict.INCORRECT
            )
        )
    with pytest.raises(IntegrityError, match="uq_feedback_anon_session_id"):
        session.flush()


@pytest.mark.parametrize(
    "bad",
    [
        {"start_s": 5.0, "end_s": 5.0, "confidence": 0.5},
        {"start_s": 0.0, "end_s": 5.0, "confidence": 1.5},
    ],
)
def test_impossible_detections_are_rejected(
    session: Session, analysis: Analysis, bad: dict[str, float]
) -> None:
    session.add(Detection(analysis_id=analysis.id, species_id=1, **bad))
    with pytest.raises(IntegrityError, match="ck_detections"):
        session.flush()


def test_deleting_a_recording_takes_everything_with_it(
    session: Session, analysis: Analysis
) -> None:
    """Two verdicts of one person on two detections: with ON DELETE SET NULL both would turn
    into "verdict on the whole analysis", a duplicate, and the recording could not be deleted.
    """
    visitor = uuid.uuid4()
    for detection in analysis.detections:
        session.add(
            Feedback(
                analysis_id=analysis.id,
                detection_id=detection.id,
                anon_session_id=visitor,
                verdict=FeedbackVerdict.CORRECT,
            )
        )
    session.flush()

    session.delete(analysis.recording)
    session.flush()

    for table in (Analysis, Detection, Feedback):
        assert session.scalar(select(func.count()).select_from(table)) == 0


def test_used_model_version_cannot_be_deleted(session: Session, analysis: Analysis) -> None:
    session.delete(analysis.model_version)
    with pytest.raises(IntegrityError, match="fk_analyses_model_version_id"):
        session.flush()
