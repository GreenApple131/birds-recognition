"""P7-T6, P7-T7: accounts, whose recordings are whose, history."""

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, select, update

from birdsound_api.auth import ACCESS_COOKIE
from birdsound_api.services import Services
from birdsound_db.models import Analysis, AnalysisStatus, Recording, User
from birdsound_worker.analysis import run_analysis
from birdsound_worker.purge import purge_expired
from birdsound_worker.runtime import Runtime

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("dummy_model", "sent")]

UPLOADS = "/api/v1/recordings"
PASSWORD = "correct horse battery"
BROWSER = {"Accept": "text/html"}
HTMX = {"HX-Request": "true"}


@pytest.fixture(autouse=True)
def _empty(services: Services) -> None:
    with services.sessions.begin() as db:
        db.execute(delete(Recording))
        db.execute(delete(User))


def _register(client: TestClient, email: str = "ann@example.org") -> dict[str, str]:
    """Headers for the requests of the new user."""
    answer = client.post("/api/v1/auth/register", data={"email": email, "password": PASSWORD})
    assert answer.status_code == 201, answer.text
    return {"X-CSRF-Token": answer.json()["csrf_token"]}


def _login(client: TestClient, email: str, password: str = PASSWORD) -> int:
    form = {"email": email, "password": password}
    return client.post("/api/v1/auth/login", data=form).status_code


def _upload(
    client: TestClient, audio: Path, headers: dict[str, str] | None = None
) -> dict[str, str]:
    files = {"file": ("a.wav", audio.read_bytes())}
    answer = client.post(UPLOADS, files=files, headers=headers)
    assert answer.status_code == 201, answer.text
    body: dict[str, str] = answer.json()
    return body


# --- accounts ------------------------------------------------------------------------------


def test_register_log_out_log_in(client: TestClient, services: Services) -> None:
    headers = _register(client)
    assert client.get("/api/v1/me").json()["email"] == "ann@example.org"
    with services.sessions() as db:
        user = db.scalars(select(User)).one()
    assert user.password_hash.startswith("$argon2id$")

    assert client.post("/api/v1/auth/logout", headers=headers).status_code == 204
    assert client.get("/api/v1/me").status_code == 401
    assert _login(client, " ANN@example.org") == 200  # the case of an email means nothing
    assert client.get("/api/v1/me").status_code == 200


def test_cookie_is_out_of_reach_of_scripts_and_other_sites(client: TestClient) -> None:
    form = {"email": "ann@example.org", "password": PASSWORD}
    cookie = client.post("/api/v1/auth/register", data=form).headers["set-cookie"].lower()
    assert ACCESS_COOKIE in cookie
    assert "httponly" in cookie
    assert "samesite=lax" in cookie


@pytest.mark.parametrize(
    ("email", "password", "status", "code"),
    [
        ("nonsense", PASSWORD, 422, "invalid_email"),
        ("a\0b@example.org", PASSWORD, 422, "invalid_email"),
        ("ANN\u0130@example.org", PASSWORD, 422, "invalid_email"),
        ("bob@example.org", "short", 422, "invalid_password"),
        ("ann@example.org", PASSWORD, 409, "email_taken"),
        ("Ann@Example.org", PASSWORD, 409, "email_taken"),
    ],
)
def test_refused_registration(
    client: TestClient, email: str, password: str, status: int, code: str
) -> None:
    _register(client)
    client.cookies.clear()
    form = {"email": email, "password": password}
    answer = client.post("/api/v1/auth/register", data=form)
    assert (answer.status_code, answer.json()["code"]) == (status, code)
    assert ACCESS_COOKIE not in client.cookies


def test_wrong_email_and_wrong_password_look_the_same(client: TestClient) -> None:
    _register(client)
    client.cookies.clear()
    answers = []
    for email in ("ann@example.org", "nobody@example.org", "a\0@b.c"):
        form = {"email": email, "password": "wrong password"}
        answer = client.post("/api/v1/auth/login", data=form)
        answers.append((answer.status_code, answer.json()["code"], answer.json()["title"]))
    assert set(answers) == {(401, "wrong_credentials", "Wrong email or password")}


def test_guessing_is_limited(client: TestClient) -> None:
    _register(client)
    statuses = [_login(client, "ann@example.org", f"guess {i}") for i in range(11)]
    assert statuses == [401] * 10 + [429]
    assert _login(client, "ANN@example.org") == 429  # the same account


def test_strangers_cannot_lock_the_owner_out(client: TestClient) -> None:
    _register(client)
    stranger = TestClient(client.app, client=("203.0.113.7", 1234))
    statuses = [_login(stranger, "ann@example.org", "guess") for _ in range(11)]
    assert statuses[-1] == 429
    assert _login(client, "ann@example.org") == 200


def test_registrations_are_limited(client: TestClient) -> None:
    form = {"email": "nonsense", "password": PASSWORD}
    statuses = [client.post("/api/v1/auth/register", data=form).status_code for _ in range(11)]
    assert statuses == [422] * 10 + [429]


def test_forged_expired_and_blocked_tokens(client: TestClient, services: Services) -> None:
    _register(client)
    token = client.cookies[ACCESS_COOKIE]
    head, body, signature = token.split(".")
    for forged in ("nonsense", f"{head}.{body}.{signature[::-1]}", f"{head}.{body}."):
        client.cookies.clear()
        client.cookies.set(ACCESS_COOKIE, forged)
        assert client.get("/api/v1/me").status_code == 401
    client.cookies.clear()
    client.cookies.set(ACCESS_COOKIE, token)
    assert client.get("/api/v1/me").status_code == 200
    with services.sessions.begin() as db:
        db.execute(update(User).values(is_active=False))
    assert client.get("/api/v1/me").status_code == 401


def test_password_never_reaches_the_log(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        _register(client)
        _login(client, "ann@example.org", PASSWORD + "!")
        client.post("/api/v1/auth/register", data={"password": PASSWORD})  # a validation error
    assert PASSWORD not in caplog.text


# --- CSRF ----------------------------------------------------------------------------------


def test_changes_need_the_token_of_this_login(
    client: TestClient, make_audio: Callable[..., Path]
) -> None:
    others = _register(client, "bob@example.org")
    client.cookies.clear()
    mine = _register(client)
    recording = _upload(client, make_audio("a.wav"), mine)["id"]
    for headers in ({}, {"X-CSRF-Token": ""}, others):
        answer = client.delete(f"{UPLOADS}/{recording}", headers=headers)
        assert (answer.status_code, answer.json()["code"]) == (403, "csrf_failed")
    assert client.get(f"{UPLOADS}/{recording}").status_code == 200  # reading needs none
    assert client.delete(f"{UPLOADS}/{recording}", headers=mine).status_code == 204


def test_another_site_cannot_log_a_visitor_in(client: TestClient) -> None:
    _register(client)
    form = {"email": "ann@example.org", "password": PASSWORD}
    for origin, status in (
        ("https://evil.example", 403),
        ("null", 403),
        ("http://testserver", 200),
    ):
        answer = client.post("/api/v1/auth/login", data=form, headers={"Origin": origin})
        assert answer.status_code == status, origin


# --- whose recordings ----------------------------------------------------------------------


def test_recordings_of_a_user_do_not_exist_for_others(
    client: TestClient, worker: Runtime, make_audio: Callable[..., Path]
) -> None:
    """DoD of P7-T6."""
    created = _upload(client, make_audio("a.wav"), _register(client))
    run_analysis(worker, uuid.UUID(created["analysis_id"]), "task")
    recording = f"{UPLOADS}/{created['id']}"
    analysis = f"/api/v1/analyses/{created['analysis_id']}"
    page = f"/analyses/{created['analysis_id']}"
    paths = (
        recording,
        f"{recording}/audio",
        analysis,
        f"{analysis}/events",
        f"{analysis}/spectrogram",
        page,
        f"{page}/3d",
        f"{page}/spectrogram.png",
    )
    for path in paths:
        assert client.get(path, follow_redirects=False).status_code in (200, 307), path

    client.cookies.clear()
    bob = _register(client, "bob@example.org")
    for path in paths:
        assert client.get(path, follow_redirects=False).status_code == 404, path
    assert client.delete(recording, headers=bob).status_code == 404
    assert client.post(f"{recording}/analyses", headers=bob).status_code == 404
    client.cookies.clear()
    for path in paths:
        assert client.get(path, follow_redirects=False).status_code == 404, path


def test_earlier_uploads_of_the_browser_join_the_account(
    client: TestClient, services: Services, make_audio: Callable[..., Path]
) -> None:
    """DoD of P7-T6."""
    audio = make_audio("a.wav")
    strangers = _upload(client, audio)
    client.cookies.clear()
    mine, old = _upload(client, audio), _upload(client, audio)
    with services.sessions.begin() as db:
        db.get_one(Recording, uuid.UUID(old["id"])).expires_at = datetime.now(UTC)
    _register(client)

    items = client.get("/api/v1/me/analyses").json()["items"]
    assert [item["recording_id"] for item in items] == [mine["id"]]
    with services.sessions() as db:
        assert db.get_one(Recording, uuid.UUID(mine["id"])).expires_at is None
        assert db.get_one(Recording, uuid.UUID(strangers["id"])).user_id is None


def test_next_person_at_the_computer_starts_anew(
    client: TestClient, make_audio: Callable[..., Path]
) -> None:
    audio = make_audio("a.wav")
    _upload(client, audio)
    headers = _register(client)
    client.post("/api/v1/auth/logout", headers=headers)
    assert not client.cookies
    _register(client, "bob@example.org")
    assert client.get("/api/v1/me/analyses").json()["items"] == []


def test_anonymous_recording_is_deleted_by_its_browser_only(
    client: TestClient, services: Services, worker: Runtime, make_audio: Callable[..., Path]
) -> None:
    created = _upload(client, make_audio("a.wav"))
    path, page = f"{UPLOADS}/{created['id']}", f"/analyses/{created['analysis_id']}"
    cookies = dict(client.cookies)
    assert "Видалити запис" in client.get(page, headers=BROWSER).text
    client.cookies.clear()
    assert client.get(path).status_code == 200  # with the address one can look
    assert "Видалити запис" not in client.get(page, headers=BROWSER).text
    assert client.delete(path).status_code == 404
    client.cookies.update(cookies)
    assert "Запис видалено" in client.delete(path, headers=HTMX).text
    assert client.get(path).status_code == 404

    assert purge_expired(worker, now=datetime.now(UTC) + timedelta(hours=1)) == 1
    assert services.media.delete_prefix(f"recordings/{created['id']}/") == 0


# --- history -------------------------------------------------------------------------------


def _analyses(services: Services, recording_id: uuid.UUID, count: int, start: datetime) -> None:
    with services.sessions.begin() as db:
        model = db.scalars(select(Analysis)).first()
        assert model is not None
        for i in range(count):  # pairs with the same time
            db.add(
                Analysis(
                    recording_id=recording_id,
                    model_version_id=model.model_version_id,
                    status=AnalysisStatus.DONE,
                    created_at=start + timedelta(seconds=i // 2),
                )
            )


def test_pages_stay_put_while_new_analyses_arrive(
    client: TestClient, services: Services, make_audio: Callable[..., Path]
) -> None:
    """DoD of P7-T7."""
    recording_id = uuid.UUID(_upload(client, make_audio("a.wav"), _register(client))["id"])
    _analyses(services, recording_id, 10, datetime(2026, 1, 1, tzinfo=UTC))
    path = "/api/v1/me/analyses"
    everything = [item["id"] for item in client.get(path).json()["items"]]
    assert len(everything) == 11

    seen: list[str] = []
    cursor = None
    for _ in range(4):
        page = client.get(path, params={"limit": 3} | ({"cursor": cursor} if cursor else {})).json()
        seen += [item["id"] for item in page["items"]]
        cursor = page["next_cursor"]
        _analyses(services, recording_id, 2, datetime.now(UTC) + timedelta(days=1))
    assert seen == everything
    assert cursor is None

    for wrong in ("nonsense", "bm9uc2Vuc2U=", "MjAyNi0wMS0wMXxhfGI="):
        assert client.get(path, params={"cursor": wrong}).status_code == 400


def test_history_page(
    client: TestClient, services: Services, worker: Runtime, make_audio: Callable[..., Path]
) -> None:
    sent_home = client.get("/history", headers=BROWSER, follow_redirects=False)
    assert (sent_home.status_code, sent_home.headers["location"]) == (303, "/login")
    headers = _register(client)
    assert "з'являться ваші записи" in client.get("/history", headers=BROWSER).text

    created = _upload(client, make_audio("a.wav"), headers)
    run_analysis(worker, uuid.UUID(created["analysis_id"]), "task")
    item = client.get("/api/v1/me/analyses").json()["items"][0]
    assert len(item["top_species"]) == 3
    page = client.get("/history", headers=BROWSER)
    assert f"/analyses/{created['analysis_id']}" in page.text
    assert headers["X-CSRF-Token"] in page.text
    assert "Показати ще" not in page.text
    assert "private" in page.headers["cache-control"]

    _analyses(services, uuid.UUID(created["id"]), 20, datetime(2026, 1, 1, tzinfo=UTC))
    assert "Показати ще" in client.get("/history", headers=BROWSER).text
    assert "<html" not in client.get("/history", headers=HTMX).text

    assert client.delete(f"{UPLOADS}/{created['id']}", headers=headers).status_code == 204
    assert client.get("/api/v1/me/analyses").json()["items"] == []
