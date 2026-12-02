"""Unit tests for message schemas, ``MessageRepository``, and ``MessageService``."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.core.exceptions import NotFoundError
from app.models.conversation import Conversation
from app.models.message import Message
from app.repositories.message_repository import VISIBLE_ROLES, MessageRepository
from app.schemas.message import FeedbackUpdate, MessageOut, PaginatedMessages
from app.services.message_service import MessageService


def _make_message(
    conversation_id: uuid.UUID,
    *,
    sequence: int = 1,
    role: str = "assistant",
    content: str = "Hello!",
    feedback: str | None = None,
) -> Message:
    """Build an in-memory ``Message`` ORM instance for mocked repository tests."""
    return Message(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        sequence=sequence,
        role=role,
        content=content,
        thinking=None,
        rich_blocks=None,
        feedback=feedback,
        is_stopped=False,
        token_usage=None,
        created_at=datetime.now(UTC),
    )


class TestMessageSchemas:
    """Pydantic v2 validation tests for message and feedback schemas."""

    def test_feedback_update_accepts_valid_values_and_null(self) -> None:
        """``FeedbackUpdate`` accepts ``up``, ``down``, and explicit ``None``."""
        assert FeedbackUpdate(feedback="up").feedback == "up"
        assert FeedbackUpdate(feedback="down").feedback == "down"
        assert FeedbackUpdate(feedback=None).feedback is None

    def test_feedback_update_rejects_missing_key_or_invalid_value(self) -> None:
        """Empty payload ``{}`` and unknown strings fail Pydantic validation."""
        with pytest.raises(ValidationError):
            FeedbackUpdate.model_validate({})
        with pytest.raises(ValidationError):
            FeedbackUpdate.model_validate({"feedback": "meh"})

    def test_message_out_and_paginated_messages_serialize_from_orm(self) -> None:
        """``MessageOut`` serializes ORM attributes into ``PaginatedMessages``."""
        conv_id = uuid.uuid4()
        orm_msg = _make_message(conv_id, sequence=4, role="user", content="Prompt")
        out = MessageOut.model_validate(orm_msg)
        page = PaginatedMessages(items=[out], total=1, limit=100, offset=0)
        assert page.total == 1
        assert page.items[0].sequence == 4
        assert page.items[0].role == "user"


class TestMessageRepository:
    """Unit tests for ``MessageRepository`` using a mocked ``AsyncSession``."""

    async def test_list_visible_messages_filters_roles_orders_and_scopes_user(self) -> None:
        """Filters to ``user``/``assistant``, orders ``sequence ASC``, and joins user."""
        conv_id = uuid.uuid4()
        user_id = uuid.uuid4()
        m1 = _make_message(conv_id, sequence=2, role="user", content="Hi")
        m2 = _make_message(conv_id, sequence=4, role="assistant", content="Hello")

        session = MagicMock()
        session.scalar = AsyncMock(return_value=2)
        scalars_result = MagicMock()
        scalars_result.all.return_value = [m1, m2]
        session.scalars = AsyncMock(return_value=scalars_result)

        repo = MessageRepository(session)
        items, total = await repo.list_visible_messages(
            conv_id,
            user_id=user_id,
            limit=50,
            offset=10,
        )

        assert VISIBLE_ROLES == ("user", "assistant")
        assert total == 2
        assert items == [m1, m2]

        count_sql = str(session.scalar.call_args.args[0])
        assert "JOIN conversations" in count_sql
        assert "conversations.user_id" in count_sql
        assert "messages.role IN" in count_sql

        list_sql = str(session.scalars.call_args.args[0])
        assert "JOIN conversations" in list_sql
        assert "ORDER BY messages.sequence ASC" in list_sql

    async def test_list_visible_messages_without_user_id_skips_join(self) -> None:
        """Allows internal callers to query without joining ``conversations``."""
        conv_id = uuid.uuid4()
        session = MagicMock()
        session.scalar = AsyncMock(return_value=0)
        scalars_result = MagicMock()
        scalars_result.all.return_value = []
        session.scalars = AsyncMock(return_value=scalars_result)

        repo = MessageRepository(session)
        items, total = await repo.list_visible_messages(conv_id)
        assert items == []
        assert total == 0
        assert "JOIN conversations" not in str(session.scalars.call_args.args[0])

    async def test_create_message_flushes_refreshes_and_bumps_updated_at(self) -> None:
        """``create_message`` persists the row and bumps ``conversations.updated_at``."""
        conv_id = uuid.uuid4()
        user_id = uuid.uuid4()
        session = MagicMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        session.execute = AsyncMock()

        repo = MessageRepository(session)
        created = await repo.create_message(
            conv_id,
            role="user",
            content="Test prompt",
            user_id=user_id,
        )

        assert created.conversation_id == conv_id
        assert created.role == "user"
        assert created.content == "Test prompt"
        session.add.assert_called_once_with(created)
        assert session.flush.await_count == 2
        session.refresh.assert_awaited_once_with(created)
        session.execute.assert_awaited_once()
        bump_sql = str(session.execute.call_args.args[0])
        assert "UPDATE conversations" in bump_sql
        assert "clock_timestamp()" in bump_sql
        assert "conversations.user_id" in bump_sql

    async def test_truncate_from_sequence_executes_range_delete(self) -> None:
        """``truncate_from_sequence`` deletes ``sequence >= min_sequence``."""
        conv_id = uuid.uuid4()
        user_id = uuid.uuid4()
        session = MagicMock()
        result_proxy = MagicMock()
        result_proxy.rowcount = 3
        session.execute = AsyncMock(return_value=result_proxy)
        session.flush = AsyncMock()

        repo = MessageRepository(session)
        deleted = await repo.truncate_from_sequence(conv_id, 5, user_id=user_id)

        assert deleted == 3
        session.flush.assert_awaited_once()
        delete_sql = str(session.execute.call_args.args[0])
        assert "DELETE FROM messages" in delete_sql
        assert "messages.sequence >=" in delete_sql
        assert "conversations.user_id" in delete_sql

        # rowcount=None gracefully normalizes to 0
        result_proxy.rowcount = None
        assert await repo.truncate_from_sequence(conv_id, 5) == 0

    async def test_get_preceding_user_message_queries_latest_prior_user_row(self) -> None:
        """``get_preceding_user_message`` selects ``role='user'`` ordered DESC."""
        conv_id = uuid.uuid4()
        user_id = uuid.uuid4()
        prior_user = _make_message(conv_id, sequence=3, role="user", content="Prior")
        session = MagicMock()
        session.scalar = AsyncMock(return_value=prior_user)

        repo = MessageRepository(session)
        found = await repo.get_preceding_user_message(conv_id, 6, user_id=user_id)

        assert found is prior_user
        sql = str(session.scalar.call_args.args[0])
        assert "messages.role =" in sql
        assert "messages.sequence <" in sql
        assert "ORDER BY messages.sequence DESC" in sql
        assert "conversations.user_id" in sql

    async def test_update_feedback_handles_visible_missing_and_hidden_roles(self) -> None:
        """Updates visible messages; returns ``None`` for missing or ``tool`` rows."""
        conv_id = uuid.uuid4()
        user_id = uuid.uuid4()
        assistant_msg = _make_message(conv_id, sequence=2, role="assistant", content="Ans")
        tool_msg = _make_message(conv_id, sequence=3, role="tool", content="{}")

        session = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        repo = MessageRepository(session)

        # Missing row -> None
        session.scalar = AsyncMock(return_value=None)
        assert await repo.update_feedback(conv_id, assistant_msg.id, "up") is None
        session.flush.assert_not_awaited()

        # Internal tool row -> None (no flush)
        session.scalar = AsyncMock(return_value=tool_msg)
        assert await repo.update_feedback(conv_id, tool_msg.id, "up") is None
        session.flush.assert_not_awaited()

        # Visible row -> set "up", then clear to None
        session.scalar = AsyncMock(return_value=assistant_msg)
        updated_up = await repo.update_feedback(
            conv_id,
            assistant_msg.id,
            "up",
            user_id=user_id,
        )
        assert updated_up is assistant_msg
        assert assistant_msg.feedback == "up"
        session.flush.assert_awaited_once()
        session.refresh.assert_awaited_once_with(assistant_msg)

        updated_clear = await repo.update_feedback(
            conv_id,
            assistant_msg.id,
            None,
            user_id=user_id,
        )
        assert updated_clear is assistant_msg
        assert assistant_msg.feedback is None


class TestMessageService:
    """Unit tests for ``MessageService`` ownership checks and delegation."""

    async def test_list_messages_raises_404_when_conversation_missing_or_foreign(self) -> None:
        """Raises ``NotFoundError`` without querying messages if thread unowned."""
        user_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        msg_repo = MagicMock()
        msg_repo.list_visible_messages = AsyncMock()
        conv_repo = MagicMock()
        conv_repo.get_by_id_for_user = AsyncMock(return_value=None)

        service = MessageService(msg_repo, conv_repo)
        with pytest.raises(NotFoundError, match="Conversation not found"):
            await service.list_messages(user_id, conv_id)
        msg_repo.list_visible_messages.assert_not_awaited()

    async def test_list_messages_returns_paginated_messages_for_owner(self) -> None:
        """Returns ``PaginatedMessages`` when conversation ownership succeeds."""
        user_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        conv = Conversation(
            id=conv_id,
            user_id=user_id,
            title="Chat",
            model="gemma4:e2b",
            is_pinned=False,
        )
        m1 = _make_message(conv_id, sequence=1, role="user", content="Hi")
        msg_repo = MagicMock()
        msg_repo.list_visible_messages = AsyncMock(return_value=([m1], 1))
        conv_repo = MagicMock()
        conv_repo.get_by_id_for_user = AsyncMock(return_value=conv)

        service = MessageService(msg_repo, conv_repo)
        page = await service.list_messages(user_id, conv_id, limit=50, offset=0)

        assert page.total == 1
        assert page.limit == 50
        assert page.offset == 0
        assert [m.id for m in page.items] == [m1.id]

    async def test_update_feedback_raises_404_for_missing_conv_or_message(self) -> None:
        """Raises ``NotFoundError`` when conversation or visible message is missing."""
        user_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        msg_id = uuid.uuid4()
        conv = Conversation(
            id=conv_id,
            user_id=user_id,
            title="T",
            model="gemma4:e2b",
            is_pinned=False,
        )

        msg_repo = MagicMock()
        msg_repo.update_feedback = AsyncMock(return_value=None)
        conv_repo = MagicMock()
        conv_repo.get_by_id_for_user = AsyncMock(return_value=None)

        service = MessageService(msg_repo, conv_repo)
        with pytest.raises(NotFoundError, match="Conversation not found"):
            await service.update_feedback(user_id, conv_id, msg_id, FeedbackUpdate(feedback="up"))

        conv_repo.get_by_id_for_user = AsyncMock(return_value=conv)
        with pytest.raises(NotFoundError, match="Message not found"):
            await service.update_feedback(user_id, conv_id, msg_id, FeedbackUpdate(feedback="down"))

    async def test_update_feedback_returns_updated_message_out(self) -> None:
        """Returns ``MessageOut`` when conversation and visible message exist."""
        user_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        conv = Conversation(
            id=conv_id,
            user_id=user_id,
            title="T",
            model="gemma4:e2b",
            is_pinned=False,
        )
        updated_msg = _make_message(conv_id, sequence=2, role="assistant", feedback="up")

        msg_repo = MagicMock()
        msg_repo.update_feedback = AsyncMock(return_value=updated_msg)
        conv_repo = MagicMock()
        conv_repo.get_by_id_for_user = AsyncMock(return_value=conv)

        service = MessageService(msg_repo, conv_repo)
        result = await service.update_feedback(
            user_id,
            conv_id,
            updated_msg.id,
            FeedbackUpdate(feedback="up"),
        )
        assert result.id == updated_msg.id
        assert result.feedback == "up"
