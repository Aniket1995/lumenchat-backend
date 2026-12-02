"""Attachment upload, content streaming, PDF text preview, and draft deletion routes."""

from __future__ import annotations

import uuid
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from fastapi.responses import FileResponse

from app.core.config import Settings, get_settings
from app.core.dependencies import (
    get_attachment_service,
    get_current_user,
    rate_limit_chat,
)
from app.models.user import User
from app.schemas.attachment import AttachmentOut, AttachmentTextOut
from app.services.attachment_service import AttachmentService

router = APIRouter(prefix="/attachments", tags=["attachments"])


def _build_inline_content_disposition(filename: str) -> str:
    """Build an HTTP-safe ``Content-Disposition: inline`` header for ASCII and UTF-8 names."""
    cleaned = filename.replace('"', "").replace("\r", "").replace("\n", "")
    ascii_name = cleaned.encode("ascii", "ignore").decode("ascii").strip() or "attachment"
    if ascii_name == cleaned:
        return f'inline; filename="{ascii_name}"'
    utf8_name = quote(cleaned, safe="")
    return f"inline; filename=\"{ascii_name}\"; filename*=UTF-8''{utf8_name}"


@router.post(
    "",
    response_model=AttachmentOut,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_chat)],
)
async def upload_attachment(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    attachment_service: AttachmentService = Depends(get_attachment_service),
) -> AttachmentOut:
    """Upload, validate, process, and stage an image or PDF attachment."""
    # WHY: Read at most MAX_ATTACHMENT_BYTES + 1 bytes so oversized uploads fail
    # immediately with 422 without buffering arbitrarily large payloads in memory.
    data = await file.read(settings.MAX_ATTACHMENT_BYTES + 1)
    return await attachment_service.upload_attachment(
        current_user.id,
        filename=file.filename,
        content_type=file.content_type,
        data=data,
    )


@router.get(
    "/{attachment_id}/content",
    status_code=status.HTTP_200_OK,
)
async def get_attachment_content(
    attachment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    attachment_service: AttachmentService = Depends(get_attachment_service),
) -> FileResponse:
    """Stream the raw image or PDF binary for an authenticated attachment owner."""
    file_path, mime_type, filename = await attachment_service.get_attachment_content(
        current_user.id,
        attachment_id,
    )
    return FileResponse(
        path=file_path,
        media_type=mime_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=3600",
            "Content-Disposition": _build_inline_content_disposition(filename),
        },
    )


@router.get(
    "/{attachment_id}/text",
    response_model=AttachmentTextOut,
    status_code=status.HTTP_200_OK,
)
async def get_attachment_text(
    attachment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    attachment_service: AttachmentService = Depends(get_attachment_service),
) -> AttachmentTextOut:
    """Return extracted text and scan status metadata for an owned PDF attachment."""
    return await attachment_service.get_attachment_text(
        current_user.id,
        attachment_id,
    )


@router.delete(
    "/{attachment_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_attachment(
    attachment_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    attachment_service: AttachmentService = Depends(get_attachment_service),
) -> Response:
    """Delete an unlinked draft attachment owned by the authenticated user."""
    await attachment_service.delete_draft_attachment(
        current_user.id,
        attachment_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)
