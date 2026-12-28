"""Photos of the species: somebody's work, so never without author, source and license."""

import json
from pathlib import Path

import pytest
from PIL import Image

from birdsound_ml.data.fetch_photos import plain, short_license
from birdsound_ml.data.species import load_species

WEB = Path(__file__).parents[2] / "apps/web"
CREDITS = json.loads((WEB / "species_photos.json").read_text(encoding="utf-8"))


def test_every_species_has_a_photo() -> None:
    assert set(CREDITS) == {s.code for s in load_species()}


@pytest.mark.parametrize("code", sorted(CREDITS))
def test_photo_is_free_credited_and_small(code: str) -> None:
    credit = CREDITS[code]
    assert credit["author"]
    assert credit["source_url"].startswith("https://commons.wikimedia.org/wiki/File:")
    assert credit["license_name"].startswith(("CC BY ", "CC BY-SA ", "CC0"))
    assert credit["license_url"].startswith("https://creativecommons.org/")

    path = WEB / "static/species" / f"{code}.jpg"
    assert path.stat().st_size < 200_000
    with Image.open(path) as image:
        assert image.size == (credit["width"], credit["height"])
        assert max(image.size) <= 800
        assert not image.getexif()  # cameras write the place into the file


def test_names_come_without_markup() -> None:
    assert plain('<a href="//x">Ada &amp; Bob</a>\n ') == "Ada & Bob"


@pytest.mark.parametrize("name", ["GFDL 1.2", "CC BY-NC 4.0", "CC BY-ND 2.0", ""])
def test_other_licenses_are_refused(name: str) -> None:
    with pytest.raises(ValueError, match="license"):
        short_license(name)
