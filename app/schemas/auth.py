"""Authentication and user identity Pydantic v2 schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


def _normalize_email(value: Any) -> Any:
    """Strip surrounding whitespace and lowercase email strings before validation."""
    if isinstance(value, str):
        return value.strip().lower()
    return value


class RegisterRequest(BaseModel):
    """Payload for ``POST /api/v1/auth/register``."""

    email: EmailStr
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=8, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def _clean_email(cls, value: Any) -> Any:
        """Normalize registration email to stripped lowercase."""
        return _normalize_email(value)

    @field_validator("username", mode="before")
    @classmethod
    def _clean_username(cls, value: Any) -> Any:
        """Strip leading/trailing whitespace so blank-padded usernames fail min_length."""
        if isinstance(value, str):
            return value.strip()
        return value


class LoginRequest(BaseModel):
    """Payload for ``POST /api/v1/auth/login``."""

    email: EmailStr
    password: str = Field(min_length=1, max_length=128)

    @field_validator("email", mode="before")
    @classmethod
    def _clean_email(cls, value: Any) -> Any:
        """Normalize login email to stripped lowercase."""
        return _normalize_email(value)


class UserOut(BaseModel):
    """Public user representation returned by auth endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: EmailStr
    username: str
    created_at: datetime


class AuthTokenResponse(BaseModel):
    """Response returned on successful registration or login."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    user: UserOut


class LogoutResponse(BaseModel):
    """Response returned on successful token revocation."""

    detail: str = "Logged out"
