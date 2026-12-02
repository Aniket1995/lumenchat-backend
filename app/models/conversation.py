"""Conversation thread ORM model with user-scoped sidebar ordering indexes."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from sqlalchemy import DDL, Boolean, ForeignKey, Index, String, desc, event, func, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin

if TYPE_CHECKING:
    from app.models.message import Message
    from app.models.user import User


class Conversation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Chat conversation thread owned by a single user."""

    __tablename__ = "conversations"

    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    title: Mapped[str] = mapped_column(
        String(255),
        default="New Chat",
        server_default=text("'New Chat'"),
        nullable=False,
    )
    model: Mapped[str] = mapped_column(
        String(120),
        default="gemma4:e2b",
        server_default=text("'gemma4:e2b'"),
        nullable=False,
    )
    is_pinned: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        server_default=text("false"),
        nullable=False,
    )

    __table_args__ = (
        # WHY: Matches the sidebar query ordering (pinned first, then most recently
        # active) so per-user conversation listing avoids filesorts.
        Index(
            "ix_conversations_user_pinned_updated",
            "user_id",
            desc("is_pinned"),
            desc("updated_at"),
        ),
        # WHY: Accelerates date_from / date_to sidebar filters on updated_at where
        # is_pinned in the primary sidebar index prevents a single range scan.
        Index(
            "ix_conversations_user_updated",
            "user_id",
            desc("updated_at"),
            desc("id"),
        ),
        Index("ix_conversations_title_lower", func.lower(title)),
        # WHY: Title search uses leading-wildcard ILIKE '%term%'; pg_trgm GIN makes
        # substring matches fast where a plain B-tree index forces sequential scans.
        Index(
            "ix_conversations_title_trgm",
            "title",
            postgresql_using="gin",
            postgresql_ops={"title": "gin_trgm_ops"},
        ),
    )

    user: Mapped[User] = relationship("User", back_populates="conversations")
    messages: Mapped[list[Message]] = relationship(
        "Message",
        back_populates="conversation",
        order_by="Message.sequence.asc()",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


# WHY: Ensures Base.metadata.create_all() test setups on fresh PostgreSQL DBs have
# pg_trgm installed before ix_conversations_title_trgm DDL runs.
event.listen(
    Conversation.__table__,
    "before_create",
    DDL("CREATE EXTENSION IF NOT EXISTS pg_trgm").execute_if(dialect="postgresql"),
)
