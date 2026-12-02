"""Conversation Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_NON_NULLABLE_UPDATE_FIELDS: tuple[str, ...] = (
    "title",
    "is_pinned",
    "model",
)


class ConversationCreate(BaseModel):
    """Request payload for ``POST /api/v1/conversations``."""

    title: str | None = Field(default=None, max_length=255)
    model: str | None = Field(default=None, max_length=120)

    @field_validator("title", "model", mode="before")
    @classmethod
    def _strip_blank_to_none(cls, value: Any) -> Any:
        """Trim surrounding whitespace and normalize blank strings to ``None``.

        WHY: Both ``title`` and ``model`` are optional on creation and fall back to
        ``"New Chat"`` and ``user_settings.default_model`` respectively when omitted
        or supplied as blank whitespace by a UI client.
        """
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else None
        return value


class ConversationUpdate(BaseModel):
    """Partial update payload for ``PATCH /api/v1/conversations/{conversation_id}``."""

    title: str | None = Field(default=None, min_length=1, max_length=255)
    is_pinned: bool | None = None
    model: str | None = Field(default=None, min_length=1, max_length=120)

    @field_validator("title", "model", mode="before")
    @classmethod
    def _strip_strings(cls, value: Any) -> Any:
        """Strip whitespace so blank-only strings fail ``min_length=1`` validation."""
        if isinstance(value, str):
            return value.strip()
        return value

    @model_validator(mode="after")
    def _reject_explicit_null_for_non_nullable_fields(self) -> ConversationUpdate:
        """Reject explicit JSON ``null`` for non-nullable ``Conversation`` columns.

        WHY: Omitting a field leaves it unchanged, whereas explicit JSON ``null``
        on ``NOT NULL`` database columns (``title``, ``is_pinned``, ``model``) must
        fail with HTTP 422 rather than causing a database integrity error.
        """
        for field_name in _NON_NULLABLE_UPDATE_FIELDS:
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null")
        return self


class ConversationOut(BaseModel):
    """Public representation of a user-owned conversation thread."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    title: str
    model: str
    is_pinned: bool
    created_at: datetime
    updated_at: datetime


class PaginatedConversations(BaseModel):
    """Paginated list response for ``GET /api/v1/conversations``."""

    items: list[ConversationOut]
    total: int
    limit: int
    offset: int
