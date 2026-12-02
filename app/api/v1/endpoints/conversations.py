"""Conversation CRUD, search/date-filtering, and export HTTP endpoints."""

from __future__ import annotations

import uuid
from datetime import date

from fastapi import APIRouter, Body, Depends, Query, Response, status

from app.core.dependencies import (
    get_conversation_service,
    get_current_user,
    get_export_service,
)
from app.models.user import User
from app.schemas.conversation import (
    ConversationCreate,
    ConversationOut,
    ConversationUpdate,
    PaginatedConversations,
)
from app.services.conversation_service import ConversationService
from app.services.export_service import ExportFormat, ExportService

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.get(
    "",
    response_model=PaginatedConversations,
    status_code=status.HTTP_200_OK,
)
async def list_conversations(
    q: str | None = Query(default=None),
    date_from: date | None = Query(default=None, alias="from"),
    date_to: date | None = Query(default=None, alias="to"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> PaginatedConversations:
    """List paginated conversations for the authenticated user with search and date filters."""
    return await conversation_service.list_conversations(
        current_user.id,
        q=q,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
        offset=offset,
    )


@router.post(
    "",
    response_model=ConversationOut,
    status_code=status.HTTP_201_CREATED,
)
async def create_conversation(
    payload: ConversationCreate = Body(default_factory=ConversationCreate),
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationOut:
    """Create a new conversation thread defaulting to ``New Chat`` and user settings."""
    return await conversation_service.create_conversation(current_user.id, payload)


@router.get(
    "/{conversation_id}",
    response_model=ConversationOut,
    status_code=status.HTTP_200_OK,
)
async def get_conversation(
    conversation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationOut:
    """Return a single conversation owned by the authenticated user."""
    return await conversation_service.get_conversation(current_user.id, conversation_id)


@router.patch(
    "/{conversation_id}",
    response_model=ConversationOut,
    status_code=status.HTTP_200_OK,
)
async def update_conversation(
    conversation_id: uuid.UUID,
    payload: ConversationUpdate,
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> ConversationOut:
    """Rename, pin/unpin, or switch the model of an owned conversation."""
    return await conversation_service.update_conversation(
        current_user.id,
        conversation_id,
        payload,
    )


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_conversation(
    conversation_id: uuid.UUID,
    current_user: User = Depends(get_current_user),
    conversation_service: ConversationService = Depends(get_conversation_service),
) -> None:
    """Delete an owned conversation and cascade-remove all its messages."""
    await conversation_service.delete_conversation(current_user.id, conversation_id)


@router.get(
    "/{conversation_id}/export",
    status_code=status.HTTP_200_OK,
)
async def export_conversation(
    conversation_id: uuid.UUID,
    export_format: ExportFormat = Query(default="md", alias="format"),
    current_user: User = Depends(get_current_user),
    export_service: ExportService = Depends(get_export_service),
) -> Response:
    """Download an owned conversation transcript as ``.md`` or ``.json``."""
    exported = await export_service.export_conversation(
        current_user.id,
        conversation_id,
        export_format,
    )
    return Response(
        content=exported.content,
        media_type=exported.media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{exported.filename}"',
        },
    )
