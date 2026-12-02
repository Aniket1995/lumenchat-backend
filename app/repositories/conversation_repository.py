"""User-scoped conversation data-access repository."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, time
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models.conversation import Conversation
from app.models.message import Message

_UPDATABLE_FIELDS: frozenset[str] = frozenset({"title", "is_pinned", "model"})


def _escape_like(term: str) -> str:
    """Escape SQL ``LIKE``/``ILIKE`` wildcards (``%``, ``_``, ``\\``) literally."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


class ConversationRepository:
    """Async SQLAlchemy repository for ``Conversation`` rows scoped by ``user_id``."""

    def __init__(self, session: AsyncSession) -> None:
        """Bind the repository to a request-scoped ``AsyncSession``."""
        self._session = session

    async def list_for_user(
        self,
        user_id: uuid.UUID,
        *,
        q: str | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[Conversation], int]:
        """Return paginated conversations owned by ``user_id`` and the matching total count.

        Filters by optional case-insensitive title substring ``q`` and inclusive UTC
        day boundaries ``date_from`` / ``date_to`` on ``Conversation.updated_at``.
        Ordered with pinned threads first, then most recently updated.
        """
        # WHY: Every query is unconditionally anchored on Conversation.user_id to
        # prevent cross-user enumeration or data leakage.
        conditions: list[Any] = [Conversation.user_id == user_id]

        if q is not None:
            cleaned_q = q.strip()
            if cleaned_q:
                escaped = _escape_like(cleaned_q)
                conditions.append(Conversation.title.ilike(f"%{escaped}%", escape="\\"))

        if date_from is not None:
            start_dt = datetime.combine(date_from, time.min, tzinfo=UTC)
            conditions.append(Conversation.updated_at >= start_dt)

        if date_to is not None:
            # WHY: Inclusive end-of-day UTC bound ensures conversations updated any time
            # on `date_to` are included without overflowing on date.max.
            end_dt = datetime.combine(date_to, time.max, tzinfo=UTC)
            conditions.append(Conversation.updated_at <= end_dt)

        count_stmt = select(func.count()).select_from(Conversation).where(*conditions)
        total = int(await self._session.scalar(count_stmt) or 0)

        stmt = (
            select(Conversation)
            .where(*conditions)
            .order_by(
                Conversation.is_pinned.desc(),
                Conversation.updated_at.desc(),
                Conversation.id.desc(),
            )
            .limit(limit)
            .offset(offset)
        )
        items = list((await self._session.scalars(stmt)).all())
        return items, total

    async def get_by_id_for_user(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Conversation | None:
        """Return the conversation if owned by ``user_id``, otherwise ``None``."""
        stmt = select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id,
        )
        return await self._session.scalar(stmt)

    async def create_for_user(
        self,
        user_id: uuid.UUID,
        *,
        title: str,
        model: str,
    ) -> Conversation:
        """Create and persist a new ``Conversation`` owned by ``user_id``."""
        conversation = Conversation(
            user_id=user_id,
            title=title,
            model=model,
        )
        self._session.add(conversation)
        await self._session.flush()
        await self._session.refresh(conversation)
        return conversation

    async def update_for_user(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
        updates: dict[str, Any],
    ) -> Conversation | None:
        """Apply partial ``updates`` to a user-owned conversation, or return ``None``.

        Raises
        ------
        ValueError
            If ``updates`` includes any field outside the allowlisted columns.
        """
        for field in updates:
            if field not in _UPDATABLE_FIELDS:
                raise ValueError(f"Unsupported conversation field: {field}")

        conversation = await self.get_by_id_for_user(conversation_id, user_id)
        if conversation is None:
            return None

        if not updates:
            return conversation

        for field, value in updates.items():
            setattr(conversation, field, value)

        await self._session.flush()
        await self._session.refresh(conversation)
        return conversation

    async def delete_for_user(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> bool:
        """Delete a user-owned conversation (cascading its messages).

        Returns ``True`` if the row existed and was deleted, ``False`` otherwise.
        """
        conversation = await self.get_by_id_for_user(conversation_id, user_id)
        if conversation is None:
            return False

        await self._session.delete(conversation)
        await self._session.flush()
        return True

    async def bump_updated_at(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> None:
        """Advance ``updated_at`` via ``clock_timestamp()`` for a user-owned thread.

        WHY: PostgreSQL ``clock_timestamp()`` advances inside multi-statement
        transactions so sidebar date-grouping and sorting reflect newly persisted
        messages immediately.
        """
        stmt = (
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                Conversation.user_id == user_id,
            )
            .values(updated_at=func.clock_timestamp())
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def list_ordered_messages_for_export(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> list[Message]:
        """Return chronological ``user``/``assistant`` messages for a user-owned thread.

        Excludes internal ``system`` and ``tool`` rows and joins ``Conversation`` on
        ``user_id`` as defense-in-depth ownership isolation.
        """
        stmt = (
            select(Message)
            .options(selectinload(Message.attachments))
            .join(Conversation, Message.conversation_id == Conversation.id)
            .where(
                Message.conversation_id == conversation_id,
                Conversation.user_id == user_id,
                Message.role.in_(("user", "assistant")),
            )
            .order_by(Message.sequence.asc())
        )
        return list((await self._session.scalars(stmt)).all())
