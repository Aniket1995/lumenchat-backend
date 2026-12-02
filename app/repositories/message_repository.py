"""User-scoped message history, creation, feedback, and truncation repository."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.conversation import Conversation
from app.models.message import Message

VISIBLE_ROLES: tuple[str, str] = ("user", "assistant")


class MessageRepository:
    """Async SQLAlchemy repository for ``Message`` persistence and sequence ordering."""

    def __init__(self, session: AsyncSession) -> None:
        """Bind the repository to a request-scoped ``AsyncSession``."""
        self._session = session

    async def list_visible_messages(
        self,
        conversation_id: uuid.UUID,
        *,
        user_id: uuid.UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[Message], int]:
        """Return paginated ``user``/``assistant`` messages ordered by ``sequence ASC``.

        Excludes internal ``system`` and ``tool`` rows. When ``user_id`` is supplied,
        joins ``Conversation`` to enforce ownership at the data-access layer.
        """
        conditions: list[Any] = [
            Message.conversation_id == conversation_id,
            Message.role.in_(VISIBLE_ROLES),
        ]
        if user_id is not None:
            conditions.append(Conversation.user_id == user_id)

        count_stmt = select(func.count()).select_from(Message)
        if user_id is not None:
            count_stmt = count_stmt.join(
                Conversation,
                Message.conversation_id == Conversation.id,
            )
        count_stmt = count_stmt.where(*conditions)
        total = int(await self._session.scalar(count_stmt) or 0)

        stmt = select(Message).options(selectinload(Message.attachments))
        if user_id is not None:
            stmt = stmt.join(Conversation, Message.conversation_id == Conversation.id)
        stmt = (
            stmt.where(*conditions)
            .order_by(Message.sequence.asc())
            .limit(limit)
            .offset(offset)
        )
        items = list((await self._session.scalars(stmt)).all())
        return items, total

    async def list_recent_visible_messages(
        self,
        conversation_id: uuid.UUID,
        *,
        user_id: uuid.UUID | None = None,
        limit: int = 16,
    ) -> list[Message]:
        """Return the latest ``limit`` visible messages ordered ``sequence ASC``.

        WHY: Fetching in ``sequence DESC`` with ``LIMIT`` and reversing in Python
        keeps LLM history construction bounded even on very long threads.
        """
        effective_limit = max(1, limit)
        conditions: list[Any] = [
            Message.conversation_id == conversation_id,
            Message.role.in_(VISIBLE_ROLES),
        ]
        stmt = select(Message).options(selectinload(Message.attachments))
        if user_id is not None:
            stmt = stmt.join(Conversation, Message.conversation_id == Conversation.id)
            conditions.append(Conversation.user_id == user_id)

        stmt = (
            stmt.where(*conditions)
            .order_by(Message.sequence.desc())
            .limit(effective_limit)
            .execution_options(populate_existing=True)
        )
        items = list((await self._session.scalars(stmt)).all())
        items.reverse()
        return items

    async def create_message(
        self,
        conversation_id: uuid.UUID,
        *,
        role: str,
        content: str,
        thinking: str | None = None,
        rich_blocks: list[dict[str, Any]] | None = None,
        feedback: str | None = None,
        is_stopped: bool = False,
        token_usage: dict[str, Any] | None = None,
        user_id: uuid.UUID | None = None,
        message_id: uuid.UUID | None = None,
    ) -> Message:
        """Insert a message, populate DB-generated fields, and bump ``updated_at``.

        WHY: PostgreSQL ``Identity()`` assigns a strictly monotonic ``sequence``
        inside the transaction, and ``clock_timestamp()`` advances
        ``conversations.updated_at`` so sidebar date-grouping reflects new activity.
        """
        message_kwargs: dict[str, Any] = {
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "thinking": thinking,
            "rich_blocks": rich_blocks,
            "feedback": feedback,
            "is_stopped": is_stopped,
            "token_usage": token_usage,
        }
        if message_id is not None:
            message_kwargs["id"] = message_id

        message = Message(**message_kwargs)
        self._session.add(message)
        await self._session.flush()
        await self._session.refresh(message)

        bump_stmt = (
            update(Conversation)
            .where(Conversation.id == conversation_id)
            .values(updated_at=func.clock_timestamp())
        )
        if user_id is not None:
            bump_stmt = bump_stmt.where(Conversation.user_id == user_id)
        await self._session.execute(bump_stmt)
        await self._session.flush()
        return message

    async def get_by_id_for_conversation(
        self,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        *,
        user_id: uuid.UUID | None = None,
    ) -> Message | None:
        """Return a message inside ``conversation_id`` if present (and user-owned)."""
        conditions: list[Any] = [
            Message.id == message_id,
            Message.conversation_id == conversation_id,
        ]
        stmt = select(Message).options(selectinload(Message.attachments))
        if user_id is not None:
            stmt = stmt.join(Conversation, Message.conversation_id == Conversation.id)
            conditions.append(Conversation.user_id == user_id)

        return await self._session.scalar(
            stmt.where(*conditions).execution_options(populate_existing=True)
        )

    async def truncate_from_sequence(
        self,
        conversation_id: uuid.UUID,
        min_sequence: int,
        *,
        user_id: uuid.UUID | None = None,
    ) -> int:
        """Delete all messages in ``conversation_id`` with ``sequence >= min_sequence``.

        Returns the number of deleted rows so Edit & Resend and Regenerate flows
        can deterministically prune stale branch suffixes inside one transaction.
        """
        conditions: list[Any] = [
            Message.conversation_id == conversation_id,
            Message.sequence >= min_sequence,
        ]
        if user_id is not None:
            # WHY: Subquery keeps DELETE portable while enforcing Conversation.user_id.
            conditions.append(
                Message.conversation_id.in_(
                    select(Conversation.id).where(
                        Conversation.id == conversation_id,
                        Conversation.user_id == user_id,
                    )
                )
            )

        stmt = delete(Message).where(*conditions)
        result = await self._session.execute(stmt)
        await self._session.flush()
        return int(result.rowcount or 0)

    async def get_preceding_user_message(
        self,
        conversation_id: uuid.UUID,
        before_sequence: int,
        *,
        user_id: uuid.UUID | None = None,
    ) -> Message | None:
        """Return the closest ``user`` message strictly preceding ``before_sequence``."""
        conditions: list[Any] = [
            Message.conversation_id == conversation_id,
            Message.role == "user",
            Message.sequence < before_sequence,
        ]
        stmt = select(Message).options(selectinload(Message.attachments))
        if user_id is not None:
            stmt = stmt.join(Conversation, Message.conversation_id == Conversation.id)
            conditions.append(Conversation.user_id == user_id)

        stmt = (
            stmt.where(*conditions)
            .order_by(Message.sequence.desc())
            .limit(1)
            .execution_options(populate_existing=True)
        )
        return await self._session.scalar(stmt)

    async def update_feedback(
        self,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        feedback: str | None,
        *,
        user_id: uuid.UUID | None = None,
    ) -> Message | None:
        """Set or clear ``feedback`` on a visible message, or return ``None`` if absent.

        WHY: Internal ``system`` and ``tool`` rows are excluded from feedback updates
        to match ``list_visible_messages`` visibility boundaries.
        """
        message = await self.get_by_id_for_conversation(
            conversation_id,
            message_id,
            user_id=user_id,
        )
        if message is None or message.role not in VISIBLE_ROLES:
            return None

        message.feedback = feedback
        await self._session.flush()
        await self._session.refresh(message)
        return message
