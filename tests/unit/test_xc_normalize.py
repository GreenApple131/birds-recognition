"""P1-T1: raw API v3 records -> candidates table (fields for split, download, attribution)."""

from typing import Any

import pytest

from birdsound_ml.data.species import Species, load_candidates
from birdsound_ml.data.xc_normalize import (
    allows_derivatives,
    candidates_frame,
    license_name,
    normalize_recording,
    parse_duration_s,
)


def record(**overrides: Any) -> dict[str, Any]:
    """Shaped like the API v3 example (synthetic values)."""
    rec: dict[str, Any] = {
        "id": "694038",
        "gen": "Parus",
        "sp": "major",
        "ssp": "",
        "grp": "birds",
        "status": "identified",
        "en": "Great Tit",
        "rec": "Test Recordist",
        "cnt": "Ukraine",
        "loc": "Kyiv",
        "lat": "50.45",
        "lon": "30.52",
        "type": "song",
        "sex": "male",
        "stage": "adult",
        "method": "field recording",
        "url": "https://xeno-canto.org/694038",
        "file": "https://xeno-canto.org/694038/download",
        "file-name": "XC694038-test.mp3",
        "lic": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "q": "A",
        "length": "4:08",
        "date": "2021-12-23",
        "uploaded": "2021-12-27",
        "also": ["Turdus merula", "Parus caeruleus"],
        "animal-seen": "yes",
        "playback-used": "no",
        "temp": None,
        "auto": "unknown",
        "smp": "44100",
        "annotation-set": [{"annotations": [{"start_time": 0.27}, {"start_time": 7.65}]}],
    }
    rec.update(overrides)
    return rec


@pytest.mark.parametrize(
    ("length", "seconds"),
    [("4:08", 248.0), ("0:05", 5.0), ("1:02:03", 3723.0), ("", None), ("n/a", None)],
)
def test_parse_duration(length: str, seconds: float | None) -> None:
    assert parse_duration_s(length) == seconds


@pytest.mark.parametrize(
    ("url", "name", "derivatives"),
    [
        ("https://creativecommons.org/licenses/by-nc-sa/4.0/", "CC BY-NC-SA 4.0", True),
        ("//creativecommons.org/licenses/by-nc-nd/2.5/", "CC BY-NC-ND 2.5", False),
        ("https://creativecommons.org/licenses/by/4.0/", "CC BY 4.0", True),
        ("https://creativecommons.org/publicdomain/zero/1.0/", "CC0 1.0", True),
        ("https://example.org/custom", None, None),
    ],
)
def test_license(url: str, name: str | None, derivatives: bool | None) -> None:
    assert license_name(url) == name
    assert allows_derivatives(name) is derivatives


def test_fields_for_split_download_and_attribution() -> None:
    row = normalize_recording(record(), "parus_major")

    assert row["source_id"] == "XC694038"
    assert row["recordist"] == "Test Recordist"  # split group
    assert row["quality"] == "A"
    assert row["duration_s"] == 248.0
    assert row["file_url"] == "https://xeno-canto.org/694038/download"
    assert row["license"] == "CC BY-NC-SA 4.0"
    assert row["attribution"] == (
        "Test Recordist, XC694038, https://xeno-canto.org/694038, CC BY-NC-SA 4.0"
    )
    assert row["secondary_species"] == ["Turdus merula", "Parus caeruleus"]
    assert row["scientific_name"] == "Parus major"
    assert (row["year"], row["month"]) == (2021, 12)
    assert row["n_annotations"] == 2
    assert row["ssp"] is None  # "" = not given
    assert row["automatic"] is None  # "unknown"
    assert row["restricted"] is False


def test_restricted_species_has_no_file_or_location() -> None:
    redacted = dict.fromkeys(("loc", "lat", "lon", "file", "file-name"), "restricted_species")
    row = normalize_recording(record(**redacted, _meta={"redacted_fields": redacted}), "x")

    assert row["restricted"] is True
    assert (row["file_url"], row["lat"], row["locality"]) == (None, None, None)


def test_unknown_quality_and_date() -> None:
    row = normalize_recording(record(q="no score", date="0000-00-00"), "parus_major")

    assert row["quality"] is None
    assert (row["year"], row["month"]) == (None, None)


def test_frame_drops_duplicates_and_sets_dtypes() -> None:
    page1 = {"recordings": [record(id="1"), record(id="2")]}
    page2 = {"recordings": [record(id="2"), record(id="3", lat="")]}  # id 2 shifted pages

    df = candidates_frame([("parus_major", [page1, page2])])

    assert df["xc_id"].tolist() == [1, 2, 3]
    assert str(df["lat"].dtype) == "Float64"
    assert df["lat"].isna().tolist() == [False, False, True]
    assert str(df["sample_rate"].dtype) == "Int64"


def test_candidates_list() -> None:
    species = load_candidates()

    assert len(species) == 20
    assert sum(s.reserve for s in species) == 5
    assert species[0].xc_query == 'sp:"parus major" area:europe grp:birds'


def test_species_code_must_match_latin() -> None:
    with pytest.raises(ValueError, match="slug"):
        Species(code="great_tit", latin="Parus major", uk="Велика синиця", en="Great Tit")
