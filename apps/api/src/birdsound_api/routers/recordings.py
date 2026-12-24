"""``/api/v1/recordings``: upload a file, read its description."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import RedirectResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from birdsound_api.access import is_owner, visible_recording
from birdsound_api.analyses import new_analysis, require_model
from birdsound_api.auth import ViewerDep
from birdsound_api.errors import ApiError, not_found
from birdsound_api.idempotency import IdempotencyKey, once
from birdsound_api.metrics import UPLOADS_REJECTED
from birdsound_api.rate_limit import limit_requests, limit_uploads
from birdsound_api.rendering import is_htmx
from birdsound_api.schemas import RecordingCreated, RecordingOut
from birdsound_api.services import AnonSessionDep, DbDep, KnownSessionDep, Services, ServicesDep
from birdsound_api.uploads import (
    CheckedAudio,
    StoredUpload,
    check_audio,
    clean_filename,
    file_from,
    flag_from,
    read_form,
    stored_on_disk,
)
from birdsound_db.analyses import enqueue
from birdsound_db.models import Recording

router = APIRouter(prefix="/api/v1/recordings", tags=["recordings"])

# The handler parses the form itself (see read_form), so FastAPI cannot see the fields.
_UPLOAD_BODY: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "auto_analyze": {"type": "boolean", "default": True},
                    },
                }
            }
        },
    }
}


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(limit_uploads)],
    openapi_extra=_UPLOAD_BODY,
)
async def upload_recording(
    request: Request,
    response: Response,
    services: ServicesDep,
    anon_session: AnonSessionDep,
    viewer: ViewerDep,
    idempotency_key: IdempotencyKey = None,
) -> RecordingCreated:
    """Only the body is read asynchronously; ffprobe, S3 and SQL block, so they get a thread."""
    try:
        form = await read_form(request, max_bytes=services.settings.max_upload_bytes)
        try:
            recording = await run_in_threadpool(
                _receive,
                services,
                file_from(form),
                Owner(viewer.id if viewer else None, anon_session),
                idempotency_key,
                auto_analyze=flag_from(form, "auto_analyze", default=True),
            )
        finally:
            await form.close()
    except ApiError as error:
        UPLOADS_REJECTED.labels(error.code).inc()
        raise
    response.headers["Location"] = f"{router.prefix}/{recording.id}"
    if is_htmx(request) and recording.analysis_id is not None:
        response.headers["HX-Redirect"] = f"/analyses/{recording.analysis_id}"
    return recording


@router.get("/{recording_id}", dependencies=[Depends(limit_requests)])
def get_recording(recording_id: uuid.UUID, db: DbDep, viewer: ViewerDep) -> RecordingOut:
    return RecordingOut.model_validate(visible_recording(db, recording_id, viewer))


@router.get(
    "/{recording_id}/audio",
    dependencies=[Depends(limit_requests)],
    status_code=307,
    response_class=RedirectResponse,
)
def get_audio(recording_id: uuid.UUID, db: DbDep, services: ServicesDep, viewer: ViewerDep) -> str:
    """The MP3 copy, once the worker has made it. Never the original: anyone with the link can
    listen, and phones write the place of the recording into the file."""
    recording = visible_recording(db, recording_id, viewer)
    if recording.preview_key is None:
        raise not_found("Audio")
    return services.media.presign_get(recording.preview_key)


@router.delete("/{recording_id}", dependencies=[Depends(limit_requests)])
def delete_recording(
    request: Request,
    recording_id: uuid.UUID,
    db: DbDep,
    services: ServicesDep,
    viewer: ViewerDep,
    anon_session: KnownSessionDep,
) -> Response:
    """Gone at once for everybody; the clean-up task removes the files within the hour."""
    recording = visible_recording(db, recording_id, viewer)
    if not is_owner(recording, viewer, anon_session):
        raise not_found("Recording")
    recording.deleted_at = datetime.now(UTC)
    db.commit()
    if is_htmx(request):
        return services.pages.render("fragments/deleted.html")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@dataclass(frozen=True)
class Owner:
    user_id: uuid.UUID | None
    anon_session: uuid.UUID


def _receive(
    services: Services,
    file: UploadFile,
    owner: Owner,
    key: uuid.UUID | None,
    *,
    auto_analyze: bool,
) -> RecordingCreated:
    settings = services.settings
    with stored_on_disk(file.file, max_bytes=settings.max_upload_bytes) as upload:

        def create() -> dict[str, Any]:
            audio = check_audio(
                upload.path,
                min_duration_s=settings.min_duration_s,
                max_duration_s=settings.max_duration_s,
            )
            name = clean_filename(file.filename)
            created = _save(services, upload, audio, name, owner, auto_analyze=auto_analyze)
            if created.analysis_id is not None:
                enqueue(services.sessions, created.analysis_id, services.queue.send_analysis)
            return created.model_dump(mode="json")

        # Not tied to the session cookie: when the first answer got lost, so did the cookie in
        # it, and the repetition arrives as a new visitor.
        fingerprint = f"{upload.sha256}:{auto_analyze}"
        answer = once(services.redis, "upload", key, fingerprint, create)
    return RecordingCreated.model_validate(answer)


def _save(
    services: Services,
    upload: StoredUpload,
    audio: CheckedAudio,
    filename: str,
    owner: Owner,
    *,
    auto_analyze: bool,
) -> RecordingCreated:
    """The object first, then the row: a row must never point at a missing file.

    The recording and its analysis are one transaction: a client that gets an error can
    simply repeat the upload.
    """
    recording_id = uuid.uuid4()
    folder = f"recordings/{recording_id}/"
    now = datetime.now(UTC)
    recording = Recording(
        id=recording_id,
        user_id=owner.user_id,
        anon_session_id=owner.anon_session if owner.user_id is None else None,
        original_filename=filename,
        storage_key=f"{folder}original.{audio.extension}",
        content_type=audio.content_type,
        codec=audio.codec,
        size_bytes=upload.size_bytes,
        duration_s=audio.duration_s,
        sample_rate=audio.sample_rate,
        channels=audio.channels,
        sha256=upload.sha256,
        created_at=now,
        # recordings of a user stay until the user deletes them
        expires_at=None
        if owner.user_id is not None
        else now + timedelta(days=services.settings.anon_retention_days),
    )
    services.media.put_file(recording.storage_key, upload.path, content_type=audio.content_type)
    try:
        with services.sessions.begin() as db:
            model = require_model(db) if auto_analyze else None
            db.add(recording)
            db.flush()
            analysis_id = None if model is None else new_analysis(db, recording_id, model).id
            created = RecordingCreated.model_validate(recording)
    except Exception:
        services.media.delete_prefix(folder)
        raise
    return created.model_copy(update={"analysis_id": analysis_id})
