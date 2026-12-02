"""Uploaded file attachment ORM model for images and PDF documents."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.message import Message


class Attachment(UUIDPrimaryKeyMixin, Base):
    """Persisted metadata and extracted text for a user-uploaded image or PDF.

    Attachments are staged against ``user_id`` (and optionally ``conversation_id``)
    at upload time, then linked to a specific ``message_id`` once the chat turn is
    committed.
    """

    __tablename__ = "attachments"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    conversation_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=True,
    )
    # WHY: Nullable at upload time so files can be uploaded before a message row
    # exists and atomically bound when the user submits the message.
    message_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("messages.id", ondelete="CASCADE"),
        nullable=True,
    )
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    mime_type: Mapped[str] = mapped_column(String(120), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extracted_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    # WHY: clock_timestamp() advances per statement inside a transaction, ensuring
    # deterministic attachment ordering even when multiple files bind together.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=text("clock_timestamp()"),
        nullable=False,
    )

    __table_args__ = (
        CheckConstraint("kind IN ('image', 'pdf')", name="kind_valid"),
        Index("ix_attachments_message_created", "message_id", "created_at"),
        Index("ix_attachments_user_created", "user_id", "created_at"),
        Index("ix_attachments_conversation_id", "conversation_id"),
        # WHY: Supports Index-Only Scans when listing storage_key values during
        # conversation deletion without touching large extracted_text heap rows.
        Index("ix_attachments_conv_user_storage", "conversation_id", "user_id", "storage_key"),
        # WHY: Isolates staged unlinked uploads (message_id IS NULL) for fast
        # orphan cleanup without scanning historically linked attachments.
        Index(
            "ix_attachments_user_unlinked_created",
            "user_id",
            "created_at",
            postgresql_where=text("message_id IS NULL"),
            sqlite_where=text("message_id IS NULL"),
        ),
    )

    message: Mapped[Message | None] = relationship(
        "Message",
        back_populates="attachments",
    )
