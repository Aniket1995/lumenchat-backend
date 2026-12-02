"""Message Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

FeedbackValue = Literal["up", "down"]
MessageRole = Literal["system", "user", "assistant", "tool"]


def _normalize_optional_model(value: str | None) -> str | None:
    """Normalize blank optional model overrides to ``None``."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


class MessageOut(BaseModel):
    """Public representation of a persisted conversation message."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    conversation_id: UUID
    sequence: int
    role: MessageRole
    content: str
    thinking: str | None = None
    rich_blocks: list[dict[str, Any]] | None = None
    feedback: FeedbackValue | None = None
    is_stopped: bool = False
    token_usage: dict[str, Any] | None = None
    created_at: datetime


class PaginatedMessages(BaseModel):
    """Paginated chronological message history response."""

    items: list[MessageOut]
    total: int
    limit: int
    offset: int


class FeedbackUpdate(BaseModel):
    """Payload for ``PATCH /api/v1/conversations/{id}/messages/{msg_id}/feedback``."""

    # WHY: ``feedback`` has no default so explicit ``{"feedback": null}`` clears
    # existing feedback while an empty payload ``{}`` fails with HTTP 422.
    feedback: FeedbackValue | None


class SendMessageRequest(BaseModel):
    """Payload for sync and SSE chat message submission (including edit-and-resend)."""

    content: str = Field(min_length=1)
    model: str | None = Field(default=None, max_length=120)
    edit_message_id: UUID | None = None

    @field_validator("content")
    @classmethod
    def _validate_non_empty_content(cls, value: str) -> str:
        """Strip outer whitespace and reject blank or whitespace-only prompts."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Message content must not be empty")
        return stripped

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str | None) -> str | None:
        """Treat empty or whitespace-only model overrides as omitted."""
        return _normalize_optional_model(value)


class RegenerateRequest(BaseModel):
    """Optional payload for sync and SSE assistant message regeneration."""

    model: str | None = Field(default=None, max_length=120)

    @field_validator("model")
    @classmethod
    def _normalize_model(cls, value: str | None) -> str | None:
        """Treat empty or whitespace-only model overrides as omitted."""
        return _normalize_optional_model(value)


class ChatTurnResponse(BaseModel):
    """Sync chat completion response pairing the user turn and assistant reply."""

    conversation_title: str
    user_message: MessageOut
    assistant_message: MessageOut
