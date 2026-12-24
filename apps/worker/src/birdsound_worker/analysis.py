"""One analysis from the claimed row to the saved detections (P6-T5).

The broker delivers a task *at least* once: a message comes back when a worker dies, and the
reaper may publish a second one. So everything here can be repeated: a run starts by claiming
the row, ends by replacing the detections, and a run that lost its claim changes nothing.
"""

import io
import logging
import tempfile
import time
import uuid
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum, auto
from pathlib import Path

import numpy as np
from celery.exceptions import SoftTimeLimitExceeded
from redis.exceptions import RedisError
from sqlalchemy import and_, delete, or_, select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from audio_core.io import AudioError, decode, make_preview
from audio_core.pipeline import Analysis as Findings
from audio_core.waveform import outline
from birdsound_common.storage import ObjectNotFoundError, StorageError
from birdsound_db.analyses import event, event_channel
from birdsound_db.models import Analysis, AnalysisStatus, Detection, Recording, Species
from birdsound_worker.metrics import (
    ANALYSES,
    AUDIO_DURATION,
    EMPTY,
    MAX_CONFIDENCE,
    QUEUE_WAIT,
    STAGE_DURATION,
)
from birdsound_worker.model_store import ModelMismatchError
from birdsound_worker.runtime import Runtime
from birdsound_worker.spectrogram import Spectrogram, draw_spectrogram

# Pauses before the retries. One more attempt than pauses.
RETRY_DELAYS_S = (10, 30, 90)
MAX_ATTEMPTS = len(RETRY_DELAYS_S) + 1

# Worth another try in a while. Everything else would fail in the same way again.
TRANSIENT = (OperationalError, StorageError, RedisError)

logger = logging.getLogger(__name__)


class Outcome(Enum):
    DONE = auto()
    FAILED = auto()
    SKIPPED = auto()  # finished already, or somebody else is working on it


class ClaimLostError(Exception):
    """The reaper took the analysis away while this process was busy with it."""


def run_analysis(runtime: Runtime, analysis_id: uuid.UUID, task_id: str) -> Outcome:
    """Raises only ``TRANSIENT`` errors; the analysis is back in ``queued`` by then."""
    analysis = _claim(runtime, analysis_id, task_id)
    if analysis is None:
        logger.info("analysis %s: nothing to do", analysis_id)
        return Outcome.SKIPPED
    if analysis.attempts > MAX_ATTEMPTS:
        # e.g. a file that makes the process run out of memory comes back again and again
        return _fail(runtime, analysis, "internal_error", "Too many attempts.")
    started = time.perf_counter()
    try:
        results = _analyse(runtime, analysis)
        with STAGE_DURATION.labels("persist").time():
            _save(runtime, analysis, results)
    except ClaimLostError:
        logger.warning("analysis %s: claim lost, result dropped", analysis_id)
        return Outcome.SKIPPED
    except AudioError as error:
        logger.info("analysis %s: %s", analysis_id, error)
        return _fail(runtime, analysis, "decode_error", "The audio in this file is damaged.")
    except SoftTimeLimitExceeded:
        return _fail(runtime, analysis, "timeout", "The analysis took too long.")
    except ModelMismatchError as error:
        logger.error("analysis %s: %s", analysis_id, error)
        return _fail(runtime, analysis, "model_config_mismatch", "The model is misconfigured.")
    except ObjectNotFoundError as error:  # a StorageError, but waiting does not bring it back
        logger.error("analysis %s: %s", analysis_id, error)
        return _fail(
            runtime, analysis, "internal_error", "A file needed for the analysis is missing."
        )
    except TRANSIENT:
        if analysis.attempts >= MAX_ATTEMPTS:
            logger.exception("analysis %s: attempts used up", analysis_id)
            return _fail(runtime, analysis, "internal_error", "The service is unavailable.")
        with suppress(ClaimLostError):
            _change(runtime, analysis, AnalysisStatus.QUEUED, progress=0.0, queued_at=_now())
        raise
    except Exception:
        logger.exception("analysis %s: unexpected error", analysis_id)
        return _fail(runtime, analysis, "internal_error", "Something went wrong.")
    _count(results, analysis.model_version.labels)
    duration = time.perf_counter() - started
    STAGE_DURATION.labels("total").observe(duration)
    logger.info(
        "analysis done",
        extra={
            "duration_ms": round(duration * 1000),
            "audio_s": round(results.findings.duration_s, 1),
            "detections": len(results.findings.detections),
            "model_version": analysis.model_version.version,
        },
    )
    return Outcome.DONE


def _claim(runtime: Runtime, analysis_id: uuid.UUID, task_id: str) -> Analysis | None:
    """``queued`` → ``processing``, for one process only.

    ``uploaded`` too: the worker can be faster than the api, which marks the row ``queued``
    after publishing. ``processing`` with the same task id is this very message delivered
    again, because the process that had it is dead.

    Never for a recording that is deleted or expired: its files would appear after the purge.
    """
    free = Analysis.status.in_([AnalysisStatus.UPLOADED, AnalysisStatus.QUEUED])
    again = and_(Analysis.status == AnalysisStatus.PROCESSING, Analysis.celery_task_id == task_id)
    exists = Analysis.recording_id.in_(
        select(Recording.id).where(
            Recording.deleted_at.is_(None),
            or_(Recording.expires_at.is_(None), Recording.expires_at > _now()),
        )
    )
    with runtime.sessions.begin() as db:
        analysis = db.scalars(
            update(Analysis)
            .where(Analysis.id == analysis_id, or_(free, again), exists)
            .values(
                status=AnalysisStatus.PROCESSING,
                attempts=Analysis.attempts + 1,
                progress=0.0,
                celery_task_id=task_id,
                started_at=_now(),
            )
            .returning(Analysis)
        ).one_or_none()
        if analysis is not None:  # loaded now, used after the session is closed
            _ = analysis.recording, analysis.model_version
    if analysis is not None:
        waiting_since = analysis.queued_at or analysis.created_at
        QUEUE_WAIT.observe(max((_now() - waiting_since).total_seconds(), 0.0))
        _publish(runtime, analysis_id, AnalysisStatus.PROCESSING, 0.0)
    return analysis


@dataclass(frozen=True)
class Results:
    findings: Findings
    spectrogram: Spectrogram
    preview: bytes
    waveform: list[int]


def _analyse(runtime: Runtime, analysis: Analysis) -> Results:
    analyzer = runtime.models.analyzer(analysis.model_version)
    preprocessing = analyzer.config.preprocessing
    reported = 0.0

    def report(share: float) -> None:
        """Analysis itself ends at 90 %. In steps: 200 updates for one file help nobody."""
        nonlocal reported
        progress = 0.9 * share
        if progress - reported >= 0.1:
            reported = progress
            _change(runtime, analysis, AnalysisStatus.PROCESSING, progress=progress)

    with tempfile.TemporaryDirectory(prefix="analysis-") as folder:
        path, preview = Path(folder) / "original", Path(folder) / "preview.mp3"
        runtime.media.get_file(analysis.recording.storage_key, path)
        with STAGE_DURATION.labels("decode").time():
            signal = decode(
                path,
                sample_rate=preprocessing.sample_rate,
                max_duration_s=runtime.settings.max_duration_s,
            )
        findings = analyzer.analyse_signal(signal, on_progress=report)
        make_preview(path, preview)
        return Results(
            findings=findings,
            spectrogram=draw_spectrogram(signal, preprocessing),
            preview=preview.read_bytes(),
            waveform=outline(signal),
        )


def _save(runtime: Runtime, analysis: Analysis, results: Results) -> None:
    """Detections and ``done`` in one transaction: nobody sees one without the other."""
    findings = results.findings
    scores_key = f"analyses/{analysis.id}/scores.npz"
    spectrogram_key = f"analyses/{analysis.id}/spectrogram.png"
    preview_key = f"recordings/{analysis.recording_id}/preview.mp3"
    runtime.media.put(scores_key, _scores(findings, analysis.model_version.labels))
    runtime.media.put(spectrogram_key, results.spectrogram.png, content_type="image/png")
    runtime.media.put(preview_key, results.preview, content_type="audio/mpeg")
    with runtime.sessions.begin() as db:
        species = _species_ids(db, analysis.model_version.labels)
        # the update comes first: it locks the row and tells whether the claim still holds
        _update_claimed(
            db,
            analysis,
            status=AnalysisStatus.DONE,
            progress=1.0,
            scores_key=scores_key,
            spectrogram_key=spectrogram_key,
            spectrogram_px_per_s=results.spectrogram.px_per_second,
            finished_at=_now(),
        )
        db.execute(delete(Detection).where(Detection.analysis_id == analysis.id))
        db.add_all(
            Detection(
                analysis_id=analysis.id,
                species_id=species[found.species],
                start_s=found.start_s,
                end_s=found.end_s,
                confidence=found.confidence,
            )
            for found in findings.detections
        )
        db.execute(
            update(Recording)
            .where(Recording.id == analysis.recording_id)
            .values(
                peak_dbfs=findings.peak_dbfs,
                preview_key=preview_key,
                waveform=results.waveform,
            )
        )
    _publish(runtime, analysis.id, AnalysisStatus.DONE, 1.0)


def _count(results: Results, labels: Sequence[str]) -> None:
    findings = results.findings
    ANALYSES.labels("done", "").inc()
    AUDIO_DURATION.observe(findings.duration_s)
    for stage, seconds in findings.timings_s.items():
        STAGE_DURATION.labels(stage).observe(seconds)
    best: dict[str, float] = {}
    for found in findings.detections:
        code = labels[found.species]
        best[code] = max(found.confidence, best.get(code, 0.0))
    for code, confidence in best.items():
        MAX_CONFIDENCE.labels(code).observe(confidence)
    if not best:
        EMPTY.inc()


def _species_ids(db: Session, labels: Sequence[str]) -> list[int]:
    """Database id for every output of the model."""
    query = select(Species.code, Species.id).where(Species.code.in_(labels))
    known = {row.code: row.id for row in db.execute(query)}
    if missing := [code for code in labels if code not in known]:
        raise ModelMismatchError(f"species unknown to the database: {', '.join(missing)}")
    return [known[code] for code in labels]


def _scores(findings: Findings, labels: Sequence[str]) -> bytes:
    """Raw probabilities of all windows: other thresholds can be tried without the model."""
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        starts_s=np.asarray(findings.starts_s, dtype=np.float32),
        probabilities=np.asarray(findings.probabilities, dtype=np.float32),
        labels=np.array(labels),
    )
    return buffer.getvalue()


def _fail(runtime: Runtime, analysis: Analysis, code: str, message: str) -> Outcome:
    try:
        _change(
            runtime,
            analysis,
            AnalysisStatus.FAILED,
            error_code=code,
            error_message=message,
            finished_at=_now(),
        )
    except ClaimLostError:
        return Outcome.SKIPPED
    ANALYSES.labels("failed", code).inc()
    logger.warning(
        "analysis failed",
        extra={"error_code": code, "model_version": analysis.model_version.version},
    )
    return Outcome.FAILED


def _change(runtime: Runtime, analysis: Analysis, status: AnalysisStatus, **values: object) -> None:
    with runtime.sessions.begin() as db:
        _update_claimed(db, analysis, status=status, **values)
    progress = values.get("progress", 0.0)
    assert isinstance(progress, float)
    _publish(runtime, analysis.id, status, progress)


def _update_claimed(db: Session, analysis: Analysis, **values: object) -> None:
    """Change the row only while it still belongs to this run."""
    changed = db.scalars(
        update(Analysis)
        .where(
            Analysis.id == analysis.id,
            Analysis.status == AnalysisStatus.PROCESSING,
            Analysis.celery_task_id == analysis.celery_task_id,
        )
        .values(**values)
        .returning(Analysis.id)
        .execution_options(synchronize_session=False)
    ).one_or_none()
    if changed is None:
        raise ClaimLostError


def _publish(
    runtime: Runtime, analysis_id: uuid.UUID, status: AnalysisStatus, progress: float
) -> None:
    """For open pages. The truth is in Postgres, so a lost event is not worth a failure."""
    try:
        runtime.redis.publish(event_channel(analysis_id), event(analysis_id, status, progress))
    except RedisError as error:
        logger.warning("analysis %s: event not published: %s", analysis_id, error)


def _now() -> datetime:
    return datetime.now(UTC)
