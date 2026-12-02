"""Message Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import inspect as sa_inspect

from app.schemas.attachment import AttachmentOut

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
    attachments: list[AttachmentOut] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _coerce_orm_with_unloaded_attachments(cls, data: Any) -> Any:
        """Guard against async lazy-loading when ``Message.attachments`` is unloaded.

        WHY: Async SQLAlchemy raises ``MissingGreenlet`` if Pydantic reads an unloaded
        relationship attribute; defaulting unloaded ``attachments`` to ``[]`` keeps
        existing non-eager message queries safe while preserving eager-loaded items.
        """
        if isinstance(data, dict) or not hasattr(data, "_sa_instance_state"):
            return data
        state = sa_inspect(data)
        attachments_value = (
            []
            if "attachments" in state.unloaded
            else list(getattr(data, "attachments", []) or [])
        )
        return {
            "id": data.id,
            "conversation_id": data.conversation_id,
            "sequence": data.sequence,
            "role": data.role,
            "content": data.content,
            "thinking": data.thinking,
            "rich_blocks": data.rich_blocks,
            "feedback": data.feedback,
            "is_stopped": False if data.is_stopped is None else data.is_stopped,
            "token_usage": data.token_usage,
            "created_at": data.created_at,
            "attachments": attachments_value,
        }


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

    content: str = Field(default="")
    model: str | None = Field(default=None, max_length=120)
    edit_message_id: UUID | None = None
    attachment_ids: list[UUID] = Field(default_factory=list, max_length=4)

    @field_validator("content")
    @classmethod
    def _strip_content(cls, value: str) -> str:
        """Strip outer whitespace while permitting empty text when attachments exist."""
        return value.strip()

    @model_validator(mode="after")
    def _validate_content_or_attachments(self) -> SendMessageRequest:
        """Reject blank prompts unless at least one attachment ID is supplied.

        WHY: Attachment-only turns store ``content == ""`` so UI bubbles do not
        render synthetic placeholder text while downstream LLM history builders
        can still synthesize a fallback instruction when needed.
        """
        if not self.content and not self.attachment_ids:
            raise ValueError("Message content must not be empty")
        return self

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
