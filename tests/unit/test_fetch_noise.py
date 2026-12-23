"""P1-T4: negatives without birds, single files out of a remote ZIP."""

import io
import zipfile

import pandas as pd
import pytest

from birdsound_ml.data.fetch_noise import (
    ESC_BIRDS,
    ESC_CATEGORIES,
    select_esc50,
    select_freefield,
)
from birdsound_ml.data.manifest import NOISE_COLUMNS, ManifestError, NoiseRow, validate_manifest
from birdsound_ml.data.remote_zip import RemoteZip


def make_zip(members: dict[str, bytes], compression: int) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


@pytest.mark.parametrize("compression", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_remote_zip_reads_one_member_without_the_rest(compression: int) -> None:
    members = {f"wav/{i}.wav": bytes([i]) * 3_000_000 for i in range(5)}
    blob = make_zip(members, compression)
    requested = []

    def fetch(start: int, end: int) -> bytes:
        requested.append(end - start + 1)
        return blob[start : end + 1]

    archive = RemoteZip(fetch, len(blob))
    requested.clear()

    assert archive.read("wav/3.wav") == members["wav/3.wav"]
    assert len(requested) == 1
    if compression == zipfile.ZIP_STORED:
        assert requested[0] < 3_010_000


def test_remote_zip_detects_corruption() -> None:
    blob = bytearray(make_zip({"a.wav": b"x" * 1000}, zipfile.ZIP_STORED))
    archive = RemoteZip(lambda s, e: bytes(blob[s : e + 1]), len(blob))
    blob[500] ^= 1

    with pytest.raises(zipfile.BadZipFile, match="CRC"):
        archive.read("a.wav")


def test_bird_categories_are_never_negatives() -> None:
    assert ESC_BIRDS.isdisjoint(ESC_CATEGORIES)
    meta = pd.DataFrame(
        {
            "filename": [f"1-{i}-A-0.wav" for i in range(6)],
            "category": ["rain", "crow", "chirping_birds", "rooster", "hen", "wind"],
            "src_file": range(6),
        }
    )

    assert set(select_esc50(meta, 20)["category"]) == {"rain", "wind"}


def test_esc_clips_of_one_original_share_a_group_and_come_last() -> None:
    meta = pd.DataFrame(
        {
            "filename": ["1-7-A-10.wav", "1-7-B-10.wav", "1-7-C-10.wav", "1-8-A-10.wav"],
            "category": "rain",
            "src_file": [7, 7, 7, 8],
        }
    )

    picked = select_esc50(meta, 2)

    assert set(picked["group"]) == {"ESC7", "ESC8"}


def test_freefield_takes_only_clips_without_birds() -> None:
    labels = pd.DataFrame({"itemid": range(100), "hasbird": [0, 1] * 50})

    picked = select_freefield(labels, 30)

    assert len(picked) == 30
    assert all(int(i.removeprefix("FF")) % 2 == 0 for i in picked["source_id"])
    assert select_freefield(labels.sample(frac=1), 30)["source_id"].tolist() == list(
        picked["source_id"]
    )


@pytest.mark.parametrize("source_id", ["FF103353", "ESC1-79113-A-5"])
def test_noise_ids_are_accepted(source_id: str) -> None:
    validate_manifest(noise_frame(source_id), NoiseRow)


@pytest.mark.parametrize("source_id", ["", "FF1/../../../x", "/etc/x", "XC1"])
def test_noise_id_that_is_unsafe_as_a_file_name_is_rejected(source_id: str) -> None:
    """The feature cache names its files after the id."""
    with pytest.raises(ManifestError):
        validate_manifest(noise_frame(source_id), NoiseRow)


def noise_frame(source_id: str) -> pd.DataFrame:
    row = dict.fromkeys(NOISE_COLUMNS, "x") | {
        "source": "esc50",
        "source_id": source_id,
        "url": "https://archive.org/x",
        "duration_s": 5.0,
        "size_bytes": 10,
        "sha256": "0" * 64,
        "local_path": "data/audio/noise/esc50/a.wav",
        "split": None,
    }
    return pd.DataFrame([row], columns=NOISE_COLUMNS)
