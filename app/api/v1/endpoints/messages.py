"""Message history retrieval, chat execution (sync & SSE), regenerate, and feedback."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Body, Depends, Query, Request, status
from fastapi.responses import StreamingResponse

from app.core.dependencies import (
    get_chat_stream_service,
    get_current_user,
    get_message_service,
    rate_limit_chat,
)
from app.models.user import User
from app.schemas.message import (
    ChatTurnResponse,
    FeedbackUpdate,
    MessageOut,
    PaginatedMessages,
    RegenerateRequest,
    SendMessageRequest,
)
from app.services.chat_stream_service import ChatStreamService
from app.services.message_service import MessageService

router = APIRouter(prefix="/conversations", tags=["messages"])

# WHY: Disabling Nginx/proxy response buffering ensures SSE token chunks flush
# immediately instead of stalling until a proxy buffer fills.
_SSE_HEADERS: dict[str, str] = {
    "X-Accel-Buffering": "no",
    "Cache-Control": "no-cache",
}


def _build_sse_headers(request: Request) -> dict[str, str]:
    """Merge SSE proxy-bypass headers with ``X-RateLimit-*`` headers set on request."""
    headers = dict(_SSE_HEADERS)
    rate_headers = getattr(request.state, "rate_limit_headers", None)
    if isinstance(rate_headers, dict):
        headers.update(rate_headers)
    return headers


@router.get(
    "/{conversation_id}/messages",
    response_model=PaginatedMessages,
    status_code=status.HTTP_200_OK,
)
async def list_messages(
    conversation_id: uuid.UUID,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    message_service: MessageService = Depends(get_message_service),
) -> PaginatedMessages:
    """Return paginated visible messages ordered chronologically by ``sequence``."""
    return await message_service.list_messages(
        current_user.id,
        conversation_id,
        limit=limit,
        offset=offset,
    )


@router.patch(
    "/{conversation_id}/messages/{message_id}/feedback",
    response_model=MessageOut,
    status_code=status.HTTP_200_OK,
)
async def update_message_feedback(
    conversation_id: uuid.UUID,
    message_id: uuid.UUID,
    payload: FeedbackUpdate,
    current_user: User = Depends(get_current_user),
    message_service: MessageService = Depends(get_message_service),
) -> MessageOut:
    """Set (``"up"`` / ``"down"``) or clear (``null``) feedback on a message."""
    return await message_service.update_feedback(
        current_user.id,
        conversation_id,
        message_id,
        payload,
    )


@router.post(
    "/{conversation_id}/messages",
    response_model=ChatTurnResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_chat)],
)
async def send_message(
    conversation_id: uuid.UUID,
    payload: SendMessageRequest,
    current_user: User = Depends(get_current_user),
    chat_service: ChatStreamService = Depends(get_chat_stream_service),
) -> ChatTurnResponse:
    """Persist a user message and return the completed assistant reply synchronously."""
    return await chat_service.send_message(
        current_user.id,
        conversation_id,
        payload,
    )


@router.post(
    "/{conversation_id}/messages/stream",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_chat)],
)
async def send_message_stream(
    conversation_id: uuid.UUID,
    payload: SendMessageRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    chat_service: ChatStreamService = Depends(get_chat_stream_service),
) -> StreamingResponse:
    """Persist a user message and stream the assistant reply as typed SSE events."""
    # WHY: Prepare and validate ownership/edit target before returning StreamingResponse
    # so 404/422 errors produce JSON error envelopes instead of 200 text/event-stream.
    prepared = await chat_service.prepare_send_turn(
        current_user.id,
        conversation_id,
        payload,
        commit_setup=True,
    )
    return StreamingResponse(
        chat_service.stream_prepared_turn(
            current_user.id,
            prepared,
            is_disconnected=request.is_disconnected,
        ),
        media_type="text/event-stream",
        headers=_build_sse_headers(request),
    )


@router.post(
    "/{conversation_id}/messages/{message_id}/regenerate",
    response_model=ChatTurnResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_chat)],
)
async def regenerate_message(
    conversation_id: uuid.UUID,
    message_id: uuid.UUID,
    payload: RegenerateRequest = Body(default_factory=RegenerateRequest),
    current_user: User = Depends(get_current_user),
    chat_service: ChatStreamService = Depends(get_chat_stream_service),
) -> ChatTurnResponse:
    """Truncate from an assistant message and regenerate its reply synchronously."""
    return await chat_service.regenerate_message(
        current_user.id,
        conversation_id,
        message_id,
        payload,
    )


@router.post(
    "/{conversation_id}/messages/{message_id}/regenerate/stream",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_chat)],
)
async def regenerate_message_stream(
    conversation_id: uuid.UUID,
    message_id: uuid.UUID,
    request: Request,
    payload: RegenerateRequest = Body(default_factory=RegenerateRequest),
    current_user: User = Depends(get_current_user),
    chat_service: ChatStreamService = Depends(get_chat_stream_service),
) -> StreamingResponse:
    """Truncate from an assistant message and stream the regenerated reply via SSE."""
    prepared = await chat_service.prepare_regenerate_turn(
        current_user.id,
        conversation_id,
        message_id,
        payload,
        commit_setup=True,
    )
    return StreamingResponse(
        chat_service.stream_prepared_turn(
            current_user.id,
            prepared,
            is_disconnected=request.is_disconnected,
        ),
        media_type="text/event-stream",
        headers=_build_sse_headers(request),
    )
