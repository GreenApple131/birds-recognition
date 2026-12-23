"""P1-T3: selection, resumable verified downloads, manifest schema. No network."""

import hashlib
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import pandas as pd
import pytest

from birdsound_ml.data import download_audio, manifest
from birdsound_ml.data.download_audio import Ledger, author_key, download_species, ranked_candidates
from birdsound_ml.data.downloader import (
    CHUNK,
    DiskFullError,
    Downloader,
    DownloadError,
    sha256_file,
)
from birdsound_ml.data.manifest import ManifestError, validate_manifest
from birdsound_ml.data.xc_client import RetryPolicy

CONTENT = bytes(range(256)) * 40


class FileServer:
    """Serves CONTENT-like bodies per path and understands Range, like xeno-canto."""

    def __init__(self, files: dict[str, bytes], fail_first: int = 0) -> None:
        self.files = files
        self.fail_first = fail_first
        self.ranges: list[str | None] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.ranges.append(request.headers.get("Range"))
        if self.fail_first:
            self.fail_first -= 1
            return httpx2.Response(503)
        body = self.files.get(request.url.path)
        if body is None:
            return httpx2.Response(404)
        headers = {"content-type": "audio/mpeg"}
        if requested := request.headers.get("Range"):
            start = int(requested.removeprefix("bytes=").rstrip("-"))
            return httpx2.Response(206, content=body[start:], headers=headers)
        return httpx2.Response(200, content=body, headers=headers)


def make_downloader(server: Any, **kwargs: Any) -> Downloader:
    options: dict[str, Any] = {
        "min_interval_s": 0,
        "min_free_bytes": 0,
        "retry": RetryPolicy(max_attempts=3),
        "sleep": lambda _: None,
    }
    return Downloader("test/0", transport=httpx2.MockTransport(server), **(options | kwargs))


URL = "https://xeno-canto.org/1/download"


def test_download_then_skip_when_hash_matches(tmp_path: Path) -> None:
    server = FileServer({"/1/download": CONTENT})
    downloader = make_downloader(server)
    dest = tmp_path / "a" / "XC1.mp3"

    first = downloader.fetch(URL, dest)
    second = downloader.fetch(URL, dest, first.sha256)

    assert first.sha256 == hashlib.sha256(CONTENT).hexdigest()
    assert (first.fetched, second.fetched) == (True, False)
    assert len(server.ranges) == 1


def test_corrupted_file_is_downloaded_again(tmp_path: Path) -> None:
    downloader = make_downloader(FileServer({"/1/download": CONTENT}))
    dest = tmp_path / "XC1.mp3"
    good = downloader.fetch(URL, dest).sha256
    dest.write_bytes(CONTENT[:-1] + b"x")

    result = downloader.fetch(URL, dest, good)

    assert result.fetched
    assert sha256_file(dest) == good


def test_file_that_changed_at_the_source_never_gets_the_final_name(tmp_path: Path) -> None:
    downloader = make_downloader(FileServer({"/1/download": b"something else"}))
    dest = tmp_path / "XC1.mp3"
    with pytest.raises(DownloadError, match="sha256"):
        downloader.fetch(URL, dest, sha256(CONTENT).hexdigest())
    assert list(tmp_path.iterdir()) == []


def test_download_stops_when_the_disk_fills_up_midway(tmp_path: Path, monkeypatch) -> None:
    free = iter([10**10, 10**10, 0])
    monkeypatch.setattr(
        "birdsound_ml.data.downloader.shutil.disk_usage",
        lambda _: SimpleNamespace(free=next(free)),
    )
    server = FileServer({"/1/download": b"x" * (3 * CHUNK)})
    with pytest.raises(DiskFullError):
        make_downloader(server, min_free_bytes=1).fetch(URL, tmp_path / "XC1.mp3")


def test_partial_file_is_resumed(tmp_path: Path) -> None:
    server = FileServer({"/1/download": CONTENT})
    dest = tmp_path / "XC1.mp3"
    (tmp_path / "XC1.mp3.part").write_bytes(CONTENT[:1000])

    make_downloader(server).fetch(URL, dest)

    assert server.ranges == ["bytes=1000-"]
    assert dest.read_bytes() == CONTENT
    assert not (tmp_path / "XC1.mp3.part").exists()


def test_retries_transient_errors_but_not_404(tmp_path: Path) -> None:
    server = FileServer({"/1/download": CONTENT}, fail_first=2)
    make_downloader(server).fetch(URL, tmp_path / "XC1.mp3")
    assert len(server.ranges) == 3

    server = FileServer({})
    with pytest.raises(DownloadError, match="404"):
        make_downloader(server).fetch(URL, tmp_path / "XC2.mp3")
    assert len(server.ranges) == 1


def test_html_page_is_not_saved_as_audio(tmp_path: Path) -> None:
    def bot_wall(_: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, text="<html>", headers={"content-type": "text/html"})

    with pytest.raises(DownloadError, match="content type"):
        make_downloader(bot_wall).fetch(URL, tmp_path / "XC1.mp3")
    assert not (tmp_path / "XC1.mp3").exists()


def test_stops_when_disk_is_almost_full(tmp_path: Path) -> None:
    downloader = make_downloader(FileServer({}), min_free_bytes=10**18)
    with pytest.raises(DiskFullError):
        downloader.fetch(URL, tmp_path / "XC1.mp3")


# --- selection -----------------------------------------------------------------------


def candidate(xc_id: int, recordist: str = "A", **overrides: Any) -> dict[str, Any]:
    row = {
        "source": "xc",
        "source_id": f"XC{xc_id}",
        "species_code": "parus_major",
        "secondary_species": [],
        "recordist": recordist,
        "quality": "A",
        "vocalization_type": "song",
        "country": "Ukraine",
        "lat": 50.0,
        "lon": 30.0,
        "date": "2024-05-01",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license": "CC BY 4.0",
        "attribution": f"{recordist}, XC{xc_id}",
        "url": f"https://xeno-canto.org/{xc_id}",
        "file_url": f"https://xeno-canto.org/{xc_id}/download",
        "duration_s": 30.0,
        "status": "identified",
        "method": "field recording",
        "file_name": f"XC{xc_id}.mp3",
    }
    return row | overrides


def test_selection_filters() -> None:
    rows = [
        candidate(1),
        candidate(2, quality="C"),
        candidate(3, duration_s=2.0),
        candidate(4, duration_s=301.0),
        candidate(5, status="questioned"),
        candidate(6, file_name="XC6.wav"),
        candidate(7, method="in the hand"),
    ]

    assert ranked_candidates(pd.DataFrame(rows))["source_id"].tolist() == ["XC1"]


def test_selection_is_round_robin_over_authors_and_capped() -> None:
    rows = [candidate(i, "Prolific") for i in range(50)]
    rows += [candidate(100, "B"), candidate(101, " prolific "), candidate(102, "C")]

    ranked = ranked_candidates(pd.DataFrame(rows))

    assert set(author_key(ranked["recordist"].head(3))) == {"prolific", "b", "c"}
    assert (author_key(ranked["recordist"]) == "prolific").sum() == 10  # cap, spelling ignored
    shuffled = pd.DataFrame(rows).sample(frac=1, random_state=7)
    assert ranked_candidates(shuffled)["source_id"].tolist() == ranked["source_id"].tolist()


def test_failed_and_duplicate_files_are_replaced_by_the_next_candidates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(download_audio, "audio_path", lambda p: tmp_path / p)
    # XC1 is missing on the server, XC3 has the same bytes as XC2
    files = {"/2/download": b"two", "/3/download": b"two", "/4/download": b"four"}
    ranked = pd.DataFrame([candidate(i, f"r{i}") for i in range(1, 6)])
    ledger = Ledger(tmp_path / "ledger.jsonl")

    df = download_species(ranked, 2, make_downloader(FileServer(files)), ledger)

    assert df["source_id"].tolist() == ["XC2", "XC4"]
    assert set(Ledger(tmp_path / "ledger.jsonl").sha256) == {"XC2", "XC3", "XC4"}
    validate_manifest(df)


# --- manifest schema -------------------------------------------------------------------


def manifest_frame(**overrides: Any) -> pd.DataFrame:
    row = candidate(1) | {
        "size_bytes": 10,
        "sha256": "0" * 64,
        "local_path": "data/audio/xc/parus_major/XC1.mp3",
        "split": None,
    }
    return pd.DataFrame([row | overrides], columns=manifest.COLUMNS)


def test_manifest_schema() -> None:
    validate_manifest(manifest_frame())
    validate_manifest(manifest_frame(lat=float("nan")))
    for bad in (
        {"local_path": "data/audio/xc/parus_major/../../../../.zshrc"},
        {"local_path": "/etc/passwd"},
        {"file_url": "http://127.0.0.1/1/download"},
        {"license_url": ""},
        {"attribution": ""},
        {"sha256": "abc"},
        {"split": "dev"},
    ):
        with pytest.raises(ManifestError):
            validate_manifest(manifest_frame(**bad))
    with pytest.raises(ManifestError, match="duplicate"):
        validate_manifest(pd.concat([manifest_frame(), manifest_frame()]))
    with pytest.raises(ManifestError, match="columns"):
        validate_manifest(manifest_frame().drop(columns="license"))
