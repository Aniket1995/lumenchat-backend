"""Unit tests for ORM models, database session lifecycle, and seed idempotency."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy import BigInteger, CheckConstraint, Identity
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSONB

from app.core.config import Settings
from app.db import session as db_session_module
from app.db.seed import (
    DEMO_CONVERSATION_TITLE,
    DEMO_EMAIL,
    run_seed,
    seed_database,
)
from app.db.seed import (
    main as seed_main,
)
from app.models import Base, Conversation, Message, User, UserSettings


class TestORMModelSchema:
    """Verify table metadata, column defaults, constraints, indexes, and cascades."""

    def test_expected_tables_registered_on_base(self) -> None:
        """Base metadata must contain all five core tables."""
        assert set(Base.metadata.tables.keys()) == {
            "users",
            "user_settings",
            "conversations",
            "messages",
            "attachments",
        }

    def test_column_defaults(self) -> None:
        """ORM columns must define the expected Python-side defaults."""
        assert User.__table__.c.is_active.default.arg is True

        settings_cols = UserSettings.__table__.c
        assert settings_cols.theme_mode.default.arg == "dark"
        assert settings_cols.default_model.default.arg == "gemma4:e2b"
        assert settings_cols.temperature.default.arg == 0.7
        assert settings_cols.stream_responses.default.arg is True
        assert settings_cols.enable_thinking.default.arg is False

        conv_cols = Conversation.__table__.c
        assert conv_cols.title.default.arg == "New Chat"
        assert conv_cols.model.default.arg == "gemma4:e2b"
        assert conv_cols.is_pinned.default.arg is False

        msg_cols = Message.__table__.c
        assert msg_cols.is_stopped.default.arg is False

    def test_check_constraints_defined(self) -> None:
        """Check constraints enforce theme_mode, temperature, role, and feedback."""
        settings_checks = {
            c.name: str(c.sqltext)
            for c in UserSettings.__table__.constraints
            if isinstance(c, CheckConstraint)
        }
        assert "ck_user_settings_theme_mode_valid" in settings_checks
        assert "light" in settings_checks["ck_user_settings_theme_mode_valid"]
        assert "dark" in settings_checks["ck_user_settings_theme_mode_valid"]
        assert "ck_user_settings_temperature_range" in settings_checks
        assert "0.0" in settings_checks["ck_user_settings_temperature_range"]
        assert "2.0" in settings_checks["ck_user_settings_temperature_range"]

        msg_checks = {
            c.name: str(c.sqltext)
            for c in Message.__table__.constraints
            if isinstance(c, CheckConstraint)
        }
        assert "ck_messages_role_valid" in msg_checks
        assert "ck_messages_feedback_valid" in msg_checks

    def test_cascade_foreign_keys_and_indexes(self) -> None:
        """Foreign keys specify ON DELETE CASCADE and required indexes exist."""
        settings_fks = list(UserSettings.__table__.foreign_keys)
        assert len(settings_fks) == 1
        assert settings_fks[0].target_fullname == "users.id"
        assert settings_fks[0].ondelete == "CASCADE"

        conv_fks = list(Conversation.__table__.foreign_keys)
        assert len(conv_fks) == 1
        assert conv_fks[0].target_fullname == "users.id"
        assert conv_fks[0].ondelete == "CASCADE"

        msg_fks = list(Message.__table__.foreign_keys)
        assert len(msg_fks) == 1
        assert msg_fks[0].target_fullname == "conversations.id"
        assert msg_fks[0].ondelete == "CASCADE"

        user_indexes = {idx.name: idx for idx in User.__table__.indexes}
        assert "ix_users_email" in user_indexes
        assert user_indexes["ix_users_email"].unique is True
        assert "ix_users_email_lower" in user_indexes
        assert user_indexes["ix_users_email_lower"].unique is True

        conv_indexes = {idx.name for idx in Conversation.__table__.indexes}
        assert {
            "ix_conversations_user_pinned_updated",
            "ix_conversations_user_updated",
            "ix_conversations_title_lower",
            "ix_conversations_title_trgm",
        }.issubset(conv_indexes)

        msg_indexes = {idx.name: idx for idx in Message.__table__.indexes}
        assert {
            "ix_messages_conversation_sequence",
            "ix_messages_conv_visible_seq",
            "ix_messages_conv_role_seq",
        }.issubset(msg_indexes)
        assert [c.name for c in msg_indexes["ix_messages_conversation_sequence"].columns] == [
            "conversation_id",
            "sequence",
        ]
        assert [c.name for c in msg_indexes["ix_messages_conv_role_seq"].columns] == [
            "conversation_id",
            "role",
            "sequence",
        ]

    def test_message_sequence_identity_jsonb_and_clock_timestamp(self) -> None:
        """Message uses BIGINT Identity, PostgreSQL JSONB, and clock_timestamp()."""
        seq_col = Message.__table__.c.sequence
        assert isinstance(seq_col.type, BigInteger)
        assert isinstance(seq_col.identity, Identity)
        assert seq_col.identity.always is False
        assert seq_col.nullable is False

        created_col = Message.__table__.c.created_at
        assert "clock_timestamp()" in str(created_col.server_default.arg)

        pg_dialect = postgresql.dialect()
        assert isinstance(Message.__table__.c.rich_blocks.type.dialect_impl(pg_dialect), JSONB)
        assert isinstance(Message.__table__.c.token_usage.type.dialect_impl(pg_dialect), JSONB)

    def test_relationships_cascade_and_passive_deletes(self) -> None:
        """Parent relationships configure delete-orphan cascade and passive_deletes."""
        user_settings_rel = User.__mapper__.relationships["settings"]
        assert "delete-orphan" in user_settings_rel.cascade
        assert user_settings_rel.passive_deletes is True
        assert user_settings_rel.uselist is False

        user_convs_rel = User.__mapper__.relationships["conversations"]
        assert "delete-orphan" in user_convs_rel.cascade
        assert user_convs_rel.passive_deletes is True

        conv_msgs_rel = Conversation.__mapper__.relationships["messages"]
        assert "delete-orphan" in conv_msgs_rel.cascade
        assert conv_msgs_rel.passive_deletes is True


class TestSessionLifecycle:
    """Verify engine singleton, disposal, and get_db_session commit/rollback behavior."""

    async def test_get_engine_and_dispose_engine_lifecycle(self) -> None:
        """get_engine caches singleton and dispose_engine disposes and resets it."""
        await db_session_module.dispose_engine()
        mock_engine = MagicMock()
        mock_engine.dispose = AsyncMock()
        test_settings = Settings(APP_ENV="test")

        with (
            patch.object(db_session_module, "get_settings", return_value=test_settings),
            patch.object(
                db_session_module, "create_async_engine", return_value=mock_engine
            ) as create_mock,
        ):
            engine_first = db_session_module.get_engine()
            engine_second = db_session_module.get_engine()
            factory_first = db_session_module.get_session_factory()
            factory_second = db_session_module.get_session_factory()

            assert engine_first is mock_engine
            assert engine_second is mock_engine
            assert factory_first is factory_second
            create_mock.assert_called_once_with(
                test_settings.DATABASE_URL,
                echo=False,
                pool_pre_ping=True,
            )

            await db_session_module.dispose_engine()
            mock_engine.dispose.assert_awaited_once()
            assert db_session_module._engine is None
            assert db_session_module._session_factory is None

    async def test_get_db_session_commits_on_success(self) -> None:
        """get_db_session commits and closes cleanly when consumer finishes normally."""
        mock_session = AsyncMock()

        @asynccontextmanager
        async def _fake_factory() -> AsyncIterator[AsyncMock]:
            yield mock_session

        with patch.object(
            db_session_module, "get_session_factory", return_value=_fake_factory
        ):
            gen = db_session_module.get_db_session()
            yielded = await anext(gen)
            assert yielded is mock_session

            with pytest.raises(StopAsyncIteration):
                await anext(gen)

        mock_session.commit.assert_awaited_once()
        mock_session.rollback.assert_not_awaited()

    async def test_get_db_session_rolls_back_on_exception(self) -> None:
        """get_db_session rolls back and propagates errors raised by caller."""
        mock_session = AsyncMock()

        @asynccontextmanager
        async def _fake_factory() -> AsyncIterator[AsyncMock]:
            yield mock_session

        with patch.object(
            db_session_module, "get_session_factory", return_value=_fake_factory
        ):
            gen = db_session_module.get_db_session()
            await anext(gen)
            with pytest.raises(RuntimeError, match="boom"):
                await gen.athrow(RuntimeError("boom"))

        mock_session.rollback.assert_awaited_once()
        mock_session.commit.assert_not_awaited()


class TestSeedUnit:
    """Verify idempotent seed logic with mocked AsyncSession."""

    async def test_seed_database_creates_records_once_and_skips_duplicates(self) -> None:
        """First run inserts demo records; second run inserts nothing."""
        mock_session = MagicMock()
        mock_session.add = MagicMock()
        mock_session.flush = AsyncMock()
        mock_session.scalar = AsyncMock(side_effect=[None, None, None])

        created_summary = await seed_database(mock_session)
        assert created_summary == {
            "user_created": True,
            "settings_created": True,
            "conversation_created": True,
            "messages_created": 2,
        }
        # User + UserSettings + Conversation + 2 Messages = 5 added objects
        assert mock_session.add.call_count == 5

        added_objects = [call.args[0] for call in mock_session.add.call_args_list]
        user_obj, settings_obj, conv_obj, msg_user, msg_assistant = added_objects
        assert isinstance(user_obj, User)
        assert user_obj.email == DEMO_EMAIL
        assert isinstance(settings_obj, UserSettings)
        assert isinstance(conv_obj, Conversation)
        assert conv_obj.title == DEMO_CONVERSATION_TITLE
        assert isinstance(msg_user, Message)
        assert msg_user.role == "user"
        assert isinstance(msg_assistant, Message)
        assert msg_assistant.role == "assistant"
        assert msg_assistant.rich_blocks is not None
        block_types = [block["type"] for block in msg_assistant.rich_blocks]
        assert block_types == ["chart", "image", "choices"]

        # Second pass: existing rows returned from DB -> zero inserts
        mock_session_existing = MagicMock()
        mock_session_existing.add = MagicMock()
        mock_session_existing.flush = AsyncMock()
        mock_session_existing.scalar = AsyncMock(
            side_effect=[user_obj, settings_obj, conv_obj]
        )

        repeat_summary = await seed_database(mock_session_existing)
        assert repeat_summary == {
            "user_created": False,
            "settings_created": False,
            "conversation_created": False,
            "messages_created": 0,
        }
        mock_session_existing.add.assert_not_called()

    async def test_run_seed_and_main_lifecycle(self) -> None:
        """run_seed opens a transaction, calls seed_database, and disposes engine."""
        mock_session = MagicMock()

        @asynccontextmanager
        async def _fake_begin() -> AsyncIterator[None]:
            yield

        mock_session.begin = _fake_begin

        @asynccontextmanager
        async def _fake_factory() -> AsyncIterator[MagicMock]:
            yield mock_session

        expected = {
            "user_created": True,
            "settings_created": True,
            "conversation_created": True,
            "messages_created": 2,
        }

        with (
            patch("app.db.seed.get_session_factory", return_value=_fake_factory),
            patch("app.db.seed.seed_database", AsyncMock(return_value=expected)) as seed_mock,
            patch("app.db.seed.dispose_engine", AsyncMock()) as dispose_mock,
        ):
            result = await run_seed()

        assert result == expected
        seed_mock.assert_awaited_once_with(mock_session)
        dispose_mock.assert_awaited_once()

        with patch("app.db.seed.asyncio.run", return_value=expected) as run_mock:
            seed_main()
        assert run_mock.call_count == 1
        # Close unawaited coroutine passed into mocked asyncio.run to avoid warnings
        coro = run_mock.call_args.args[0]
        coro.close()
