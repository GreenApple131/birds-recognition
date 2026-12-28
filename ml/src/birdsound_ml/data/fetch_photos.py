"""Photos of the species for the pages, from Wikimedia Commons.

    uv run python -m birdsound_ml.data.fetch_photos

``ml/data/photos.yaml`` says which file; author, source and license come from Commons with it.
The results are in git (``apps/web``): small, free to share, and the pages work without a
storage. Every photo is only made smaller, never cropped or recoloured.
"""

import html
import io
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import httpx2
import yaml
from PIL import Image

from birdsound_ml.paths import DATA_DIR, ML_ROOT

API = "https://commons.wikimedia.org/w/api.php"
WEB_DIR = ML_ROOT.parent / "apps/web"
LONG_SIDE_PX = 800
SOURCE_WIDTH_PX = 1280  # one of the sizes that Commons keeps ready
ATTEMPTS = 6
MAX_WAIT_S = 60.0
FREE = re.compile(r"CC0|CC BY(-SA)? \d\.\d")

logger = logging.getLogger(__name__)


def plain(markup: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", "", markup))
    return " ".join(text.split())


def short_license(name: str) -> str:
    """Refuses everything that forbids changes or commercial use, or needs its full text."""
    if FREE.match(name) is None:
        raise ValueError(f"not a license for the pages: {name!r}")
    return name


def get(client: httpx2.Client, url: str, **query: Any) -> httpx2.Response:
    """Commons limits how fast one may ask, and says how long to wait."""
    for _ in range(ATTEMPTS):
        answer = client.get(url, params=query or None)
        if answer.status_code != 429:
            break
        time.sleep(min(float(answer.headers.get("Retry-After", 10)), MAX_WAIT_S))
    return answer.raise_for_status()


def describe(client: httpx2.Client, files: list[str]) -> dict[str, dict[str, Any]]:
    answer = get(
        client,
        API,
        action="query",
        titles="|".join(f"File:{file}" for file in files),
        prop="imageinfo",
        iiprop="url|size|extmetadata",
        iiurlwidth=SOURCE_WIDTH_PX,
        format="json",
        formatversion=2,
    ).json()
    pages = answer["query"]["pages"]
    return {page["title"].removeprefix("File:"): page["imageinfo"][0] for page in pages}


def credit(info: dict[str, Any], author: str | None) -> dict[str, Any]:
    about = {key: plain(str(item["value"])) for key, item in info["extmetadata"].items()}
    return {
        "author": author or about["Artist"],
        "source_url": info["descriptionurl"],
        "license_name": short_license(about["LicenseShortName"]),
        "license_url": about["LicenseUrl"].replace("http://", "https://"),
    }


def shrink(content: bytes, target: Path) -> dict[str, int]:
    with Image.open(io.BytesIO(content)) as original:
        image = original.convert("RGB")
    image.thumbnail((LONG_SIDE_PX, LONG_SIDE_PX), Image.Resampling.LANCZOS)
    image.info.clear()  # the place and the serial number of the camera
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, quality=82, optimize=True, progressive=True)
    return {"width": image.width, "height": image.height}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    chosen = yaml.safe_load((DATA_DIR / "photos.yaml").read_text(encoding="utf-8"))
    credits = {}
    headers = {"User-Agent": "bird-photo-fetcher/1.0"}
    with httpx2.Client(headers=headers, timeout=60, follow_redirects=True) as client:
        found = describe(client, [photo["file"] for photo in chosen.values()])
        for code, photo in chosen.items():
            info = found[photo["file"]]
            written = credit(info, photo.get("author"))
            address = info["thumburl"] if info["width"] > SOURCE_WIDTH_PX else info["url"]
            target = WEB_DIR / "static/species" / f"{code}.jpg"
            credits[code] = written | shrink(get(client, address).content, target)
            logger.info("%s: %s, %s", code, written["author"], written["license_name"])
    text = json.dumps(credits, ensure_ascii=False, indent=2) + "\n"
    (WEB_DIR / "species_photos.json").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
