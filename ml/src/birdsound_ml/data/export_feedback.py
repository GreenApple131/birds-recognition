"""Verdicts of the users as a CSV, for listening and relabelling (P7-T8).

    uv run python -m birdsound_ml.data.export_feedback feedback.csv

Not a training set: a person may be wrong, joke, or press the wrong button. Somebody has to
listen first (docs/03-architecture.md, the feedback loop).
"""

import argparse
import csv
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

from sqlalchemy import select
from sqlalchemy.orm import Session, aliased

from birdsound_common.settings import PostgresSettings, load_settings
from birdsound_db.connection import make_engine
from birdsound_db.models import Analysis, Detection, Feedback, ModelVersion, Recording, Species

COLUMNS = (
    "feedback_id",
    "analysis_id",
    "detection_id",  # empty: about the whole recording, a missed bird
    "verdict",
    "species_code",  # what the person hears; empty: does not know
    "detected_species",  # what the model has answered
    "confidence",
    "start_s",
    "end_s",
    "model_version",
    "scores_key",
    "storage_key",
    "is_anonymous",
    "consent_training",
    "comment",
    "updated_at",
)

FORMULA_STARTS = tuple("=+-@＝＋－＠")  # the full-width ones count in some locales


def feedback_rows(db: Session) -> Iterator[tuple[object, ...]]:
    heard, detected = aliased(Species), aliased(Species)
    query = (
        select(Feedback, Detection, Analysis, Recording, ModelVersion.version)
        .add_columns(heard.code, detected.code)
        .join(Analysis, Feedback.analysis_id == Analysis.id)
        .join(Recording, Analysis.recording_id == Recording.id)
        .join(ModelVersion, Analysis.model_version_id == ModelVersion.id)
        .outerjoin(Detection, Feedback.detection_id == Detection.id)
        .outerjoin(heard, Feedback.species_id == heard.id)
        .outerjoin(detected, Detection.species_id == detected.id)
        .where(Recording.deleted_at.is_(None))
        .order_by(Feedback.id)
    )
    for feedback, detection, analysis, recording, version, heard_code, detected_code in db.execute(
        query
    ):
        correct = feedback.verdict.value == "correct"
        yield (
            feedback.id,
            analysis.id,
            feedback.detection_id,
            feedback.verdict.value,
            detected_code if correct else heard_code,
            detected_code,
            detection.confidence if detection else None,
            detection.start_s if detection else None,
            detection.end_s if detection else None,
            version,
            analysis.scores_key,
            recording.storage_key,
            feedback.user_id is None,
            recording.consent_training,
            harmless(feedback.comment),
            feedback.updated_at.isoformat(),
        )


def write_csv(db: Session, target: TextIO) -> int:
    writer = csv.writer(target)
    writer.writerow(COLUMNS)
    count = 0
    for row in feedback_rows(db):
        writer.writerow(row)
        count += 1
    return count


def harmless(comment: str | None) -> str | None:
    """The comment as one line that no spreadsheet runs as a formula: strangers write here.

    A cell that starts with "=" is a formula, and a new cell starts after a separator. Which one
    depends on the locale (a semicolon in the Ukrainian Excel) and is not always the comma that
    `csv` quotes, so the others are replaced.
    """
    if not comment:
        return comment
    line = " ".join(comment.replace(";", ",").split())
    return f"'{line}" if line.startswith(FORMULA_STARTS) else line


def main() -> None:
    parser = argparse.ArgumentParser(description="Export user feedback to a CSV file")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    engine = make_engine(load_settings(PostgresSettings))
    with Session(engine) as db, args.target.open("w", encoding="utf-8", newline="") as target:
        print(f"{write_csv(db, target)} rows -> {args.target}")
    engine.dispose()


if __name__ == "__main__":
    main()
