"""User account and per-user chat preferences ORM models."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.conversation import Conversation


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Registered application user owning settings and conversations."""

    __tablename__ = "users"

    email: Mapped[str] = mapped_column(
        String(320),
        unique=True,
        index=True,
        nullable=False,
    )
    username: Mapped[str] = mapped_column(String(64), nullable=False)
    hashed_password: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )

    __table_args__ = (
        # WHY: UserRepository.get_by_email filters on lower(email); a plain B-tree
        # index on email cannot satisfy lower(email) = ... lookups in PostgreSQL.
        Index("ix_users_email_lower", func.lower(email), unique=True),
    )

    # WHY: passive_deletes=True delegates child cleanup to PostgreSQL ON DELETE
    # CASCADE during bulk/DB-level deletes while keeping ORM session deletes safe.
    settings: Mapped[UserSettings | None] = relationship(
        "UserSettings",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    conversations: Mapped[list[Conversation]] = relationship(
        "Conversation",
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class UserSettings(UUIDPrimaryKeyMixin, Base):
    """Persistent UI and LLM generation preferences scoped 1:1 to a user."""

    __tablename__ = "user_settings"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    theme_mode: Mapped[str] = mapped_column(
        String(16),
        default="dark",
        server_default=text("'dark'"),
        nullable=False,
    )
    default_model: Mapped[str] = mapped_column(
        String(120),
        default="gemma4:e2b",
        server_default=text("'gemma4:e2b'"),
        nullable=False,
    )
    system_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    temperature: Mapped[float] = mapped_column(
        Float,
        default=0.7,
        server_default=text("0.7"),
        nullable=False,
    )
    stream_responses: Mapped[bool] = mapped_column(
        Boolean,
        default=True,
        server_default=text("true"),
        nullable=False,
    )
    enable_thinking: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    __table_args__ = (
        CheckConstraint("theme_mode IN ('light', 'dark')", name="theme_mode_valid"),
        CheckConstraint(
            "temperature >= 0.0 AND temperature <= 2.0",
            name="temperature_range",
        ),
    )

    user: Mapped[User] = relationship("User", back_populates="settings")
