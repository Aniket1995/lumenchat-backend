"""Unit tests for ``ConversationRepository`` using a mocked ``AsyncSession``."""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.models.conversation import Conversation
from app.models.message import Message
from app.repositories.conversation_repository import ConversationRepository, _escape_like


def _make_conversation(
    user_id: uuid.UUID,
    *,
    title: str = "New Chat",
    model: str = "gemma4:e2b",
    is_pinned: bool = False,
) -> Conversation:
    """Build an in-memory ``Conversation`` ORM instance for mocked returns."""
    now = datetime.now(UTC)
    return Conversation(
        id=uuid.uuid4(),
        user_id=user_id,
        title=title,
        model=model,
        is_pinned=is_pinned,
        created_at=now,
        updated_at=now,
    )


class TestConversationRepository:
    """Unit tests for ``ConversationRepository`` data-access methods."""

    def test_escape_like_escapes_wildcards_and_backslash(self) -> None:
        """Escapes ``\\``, ``%``, and ``_`` so ``ILIKE`` treats them literally."""
        assert _escape_like(r"100%_done\ok") == r"100\%\_done\\ok"

    async def test_list_for_user_applies_filters_and_pagination(self) -> None:
        """``list_for_user`` returns matching items + count with filter clauses."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="50% Latency", is_pinned=True)
        session = MagicMock()
        session.scalar = AsyncMock(return_value=1)
        scalars_result = MagicMock()
        scalars_result.all.return_value = [conv]
        session.scalars = AsyncMock(return_value=scalars_result)

        repo = ConversationRepository(session)
        items, total = await repo.list_for_user(
            user_id,
            q="  50%  ",
            date_from=date(2026, 12, 1),
            date_to=date(2026, 12, 2),
            limit=10,
            offset=0,
        )

        assert total == 1
        assert items == [conv]
        session.scalar.assert_awaited_once()
        session.scalars.assert_awaited_once()
        stmt_str = str(session.scalars.call_args.args[0])
        assert "conversations.user_id" in stmt_str
        assert "conversations.is_pinned DESC" in stmt_str
        assert "conversations.updated_at DESC" in stmt_str
        assert "conversations.updated_at >=" in stmt_str
        assert "conversations.updated_at <=" in stmt_str

    async def test_crud_and_export_repository_methods(self) -> None:
        """Covers create, get, update, delete, bump_updated_at, and export messages."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="Initial", model="gemma4:e2b")
        session = MagicMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        session.delete = AsyncMock()
        session.execute = AsyncMock()

        repo = ConversationRepository(session)

        # Create
        created = await repo.create_for_user(user_id, title="Initial", model="gemma4:e2b")
        assert created.user_id == user_id
        assert created.title == "Initial"
        session.add.assert_called_once_with(created)

        # Update missing -> None
        session.scalar = AsyncMock(return_value=None)
        assert await repo.update_for_user(conv.id, user_id, {"title": "X"}) is None

        # Update unsupported field -> ValueError
        with pytest.raises(ValueError, match="Unsupported conversation field"):
            await repo.update_for_user(conv.id, user_id, {"user_id": uuid.uuid4()})

        # Empty update -> returns row without flush
        session.flush.reset_mock()
        session.refresh.reset_mock()
        session.scalar = AsyncMock(return_value=conv)
        untouched = await repo.update_for_user(conv.id, user_id, {})
        assert untouched is conv
        session.flush.assert_not_awaited()
        session.refresh.assert_not_awaited()

        # Valid update -> mutates & flushes
        patched = await repo.update_for_user(
            conv.id,
            user_id,
            {"title": "Updated", "is_pinned": True},
        )
        assert patched is not None
        assert patched.title == "Updated"
        assert patched.is_pinned is True
        session.flush.assert_awaited_once()
        session.refresh.assert_awaited_once_with(conv)

        # Delete missing vs present
        session.scalar = AsyncMock(return_value=None)
        assert await repo.delete_for_user(conv.id, user_id) is False
        session.scalar = AsyncMock(return_value=conv)
        assert await repo.delete_for_user(conv.id, user_id) is True
        session.delete.assert_awaited_once_with(conv)

        # Bump updated_at
        await repo.bump_updated_at(conv.id, user_id)
        session.execute.assert_awaited_once()

        # Export message list
        msg = Message(
            id=uuid.uuid4(),
            conversation_id=conv.id,
            sequence=1,
            role="user",
            content="Hello",
            created_at=datetime.now(UTC),
        )
        scalars_result = MagicMock()
        scalars_result.all.return_value = [msg]
        session.scalars = AsyncMock(return_value=scalars_result)
        exported_msgs = await repo.list_ordered_messages_for_export(conv.id, user_id)
        assert exported_msgs == [msg]
