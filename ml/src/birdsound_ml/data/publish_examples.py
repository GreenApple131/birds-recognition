"""Put one example recording per species on its page (P7-T4).

    uv run python -m birdsound_ml.data.publish_examples

Sounds are copied unchanged, with author, source and license next to them. The spectrogram for
the 3D scene is made here, by the same code as in the worker. Running it again gives the same
result.
"""

import logging

import pandas as pd
from sqlalchemy import update
from sqlalchemy.orm import Session

from audio_core.config import PreprocessingConfig
from audio_core.io import decode
from audio_core.spectrogram import draw_spectrogram
from birdsound_common.settings import PostgresSettings, S3Settings, load_settings
from birdsound_common.storage import ObjectStorage
from birdsound_db.connection import make_engine
from birdsound_db.models import Species
from birdsound_ml.data.manifest import load_recordings
from birdsound_ml.paths import ML_ROOT

DURATION_S = (10.0, 60.0)
IDEAL_DURATION_S = 25.0
# what people usually hear from the bird; for all others it is the song
TYPICAL_SOUND = {
    "corvus_cornix": "call",
    "pica_pica": "call",
    "passer_domesticus": "call",
    "dendrocopos_major": "drumming",
}

logger = logging.getLogger(__name__)


class PublishSettings(PostgresSettings, S3Settings):
    """Where the pages read from."""


def choose_examples(recordings: pd.DataFrame) -> pd.DataFrame:
    """One per species: clear, with no other bird in the background, of the typical sound.

    Not from ND licenses. An unchanged copy would be allowed, but the 3D scene shows a
    spectrogram of it, and that is a derived work.
    """
    typical = recordings["species_code"].map(lambda code: TYPICAL_SOUND.get(code, "song"))
    suitable = recordings[
        ~recordings["license"].str.contains("ND")
        & (recordings["quality"] == "A")
        & recordings["duration_s"].between(*DURATION_S)
        & (recordings["secondary_species"].map(len) == 0)
        & (recordings["vocalization_type"] == typical)
    ]
    off = (suitable["duration_s"] - IDEAL_DURATION_S).abs()
    ordered = suitable.assign(off=off).sort_values(["species_code", "off", "source_id"])
    return ordered.drop_duplicates("species_code").drop(columns="off")


def publish(examples: pd.DataFrame, db: Session, storage: ObjectStorage) -> None:
    """The caller commits. Files go first: a page must not point at a missing one."""
    config = PreprocessingConfig()
    for row in examples.itertuples():
        key = f"species/{row.species_code}/{row.source_id}"
        path = ML_ROOT / str(row.local_path)
        signal = decode(path, sample_rate=config.sample_rate)
        picture = draw_spectrogram(signal, config).png
        storage.put(f"{key}.png", picture, content_type="image/png")
        storage.put_file(f"{key}.mp3", path, content_type="audio/mpeg")
        db.execute(
            update(Species)
            .where(Species.code == row.species_code)
            .values(
                example_audio_key=f"{key}.mp3",
                example_source_url=row.url,
                example_recordist=row.recordist,
                example_license_name=row.license,
                example_license_url=row.license_url,
            )
        )
        logger.info("%s: %s, %s, %s", row.species_code, row.source_id, row.recordist, row.license)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings(PublishSettings)
    examples = choose_examples(load_recordings())
    engine = make_engine(settings)
    with Session(engine) as db, db.begin():
        publish(examples, db, ObjectStorage(settings, settings.s3_bucket_media))
    engine.dispose()
    logger.info("%d species have an example", len(examples))


if __name__ == "__main__":
    main()
