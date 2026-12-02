"""User settings Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_NON_NULLABLE_UPDATE_FIELDS: tuple[str, ...] = (
    "theme_mode",
    "default_model",
    "temperature",
    "stream_responses",
    "enable_thinking",
)


class SettingsOut(BaseModel):
    """Public representation of a user's persistent UI and LLM settings."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    theme_mode: Literal["light", "dark"]
    default_model: str
    system_prompt: str | None
    temperature: float
    stream_responses: bool
    enable_thinking: bool
    updated_at: datetime


class SettingsUpdate(BaseModel):
    """Partial update payload for ``PATCH /api/v1/settings``."""

    theme_mode: Literal["light", "dark"] | None = None
    default_model: str | None = Field(default=None, min_length=1, max_length=120)
    system_prompt: str | None = Field(default=None, max_length=4000)
    temperature: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
    )
    stream_responses: bool | None = None
    enable_thinking: bool | None = None

    @field_validator("default_model", mode="before")
    @classmethod
    def _clean_default_model(cls, value: Any) -> Any:
        """Strip whitespace so blank-only model identifiers fail min_length validation."""
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("temperature", mode="before")
    @classmethod
    def _reject_bool_temperature(cls, value: Any) -> Any:
        """Reject Python booleans for ``temperature`` (``bool`` subclasses ``int``)."""
        # WHY: Pydantic non-strict float coercion accepts True/False as 1.0/0.0,
        # which masks client type errors on numeric temperature inputs.
        if isinstance(value, bool):
            raise ValueError("temperature must be a number between 0.0 and 2.0")
        return value

    @model_validator(mode="after")
    def _reject_explicit_null_for_non_nullable_fields(self) -> SettingsUpdate:
        """Reject explicit JSON ``null`` for non-nullable ``UserSettings`` columns.

        WHY: ``system_prompt`` is nullable and accepts explicit ``null`` to clear
        it, whereas ``theme_mode``, ``default_model``, ``temperature``,
        ``stream_responses``, and ``enable_thinking`` are ``NOT NULL`` in
        PostgreSQL; omitting them leaves them unchanged, while explicit ``null``
        must return HTTP 422 instead of triggering a database integrity error.
        """
        for field_name in _NON_NULLABLE_UPDATE_FIELDS:
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null")
        return self
