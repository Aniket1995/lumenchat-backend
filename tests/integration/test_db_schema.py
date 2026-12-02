"""Integration tests verifying PostgreSQL 16 schema, sequence ordering, cascades, and seed."""

from __future__ import annotations

from collections.abc import AsyncIterator
from urllib.parse import urlparse

import asyncpg
import pytest
import pytest_asyncio
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings
from app.db.seed import DEMO_CONVERSATION_TITLE, DEMO_EMAIL, seed_database
from app.models import Base, Conversation, Message, User, UserSettings


def _test_db_urls() -> tuple[str, str, str]:
    """Derive test DB URL and admin DB DSN from configured ``DATABASE_URL``."""
    base_url = get_settings().DATABASE_URL
    parsed = urlparse(base_url)
    test_db_name = f"{parsed.path.lstrip('/')}_test"
    test_url = parsed._replace(path=f"/{test_db_name}").geturl()
    admin_asyncpg_dsn = (
        parsed._replace(scheme="postgresql", path="/postgres").geturl()
    )
    return test_url, admin_asyncpg_dsn, test_db_name


async def _ensure_test_database_exists() -> str:
    """Create the ``*_test`` PostgreSQL database if absent and return its asyncpg URL."""
    test_url, admin_dsn, test_db_name = _test_db_urls()
    conn = await asyncpg.connect(admin_dsn)
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1",
            test_db_name,
        )
        if not exists:
            # WHY: Identifiers cannot be bound as query parameters in CREATE DATABASE.
            await conn.execute(f'CREATE DATABASE "{test_db_name}"')
    finally:
        await conn.close()
    return test_url


@pytest_asyncio.fixture
async def pg_engine() -> AsyncIterator[AsyncEngine]:
    """Provide a clean PostgreSQL schema per test module and dispose cleanly."""
    test_url = await _ensure_test_database_exists()
    engine = create_async_engine(test_url, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield engine
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


@pytest_asyncio.fixture
async def db_session(pg_engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """Provide an isolated ``AsyncSession`` truncated cleanly after each test."""
    factory = async_sessionmaker(pg_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    async with pg_engine.begin() as conn:
        await conn.execute(
            text(
                "TRUNCATE TABLE messages, conversations, user_settings, users "
                "RESTART IDENTITY CASCADE"
            )
        )


class TestPostgresSchemaIntegration:
    """Real PostgreSQL 16 verification of defaults, constraints, sequence, and cascades."""

    async def test_defaults_and_same_transaction_sequence_ordering(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Multi-message insert in one transaction assigns strict monotonic sequences."""
        user = User(
            email="alice@example.com",
            username="Alice",
            hashed_password="hashed-password",
        )
        settings = UserSettings(user=user)
        conversation = Conversation(user=user)
        db_session.add_all([user, settings, conversation])
        await db_session.flush()

        assert user.is_active is True
        assert settings.theme_mode == "dark"
        assert settings.default_model == "gemma4:e2b"
        assert settings.temperature == 0.7
        assert settings.stream_responses is True
        assert settings.enable_thinking is False
        assert conversation.title == "New Chat"
        assert conversation.is_pinned is False

        # Insert 3 messages within the exact same transaction
        m1 = Message(conversation_id=conversation.id, role="user", content="First")
        m2 = Message(conversation_id=conversation.id, role="assistant", content="Second")
        m3 = Message(conversation_id=conversation.id, role="user", content="Third")
        db_session.add(m1)
        await db_session.flush()
        db_session.add(m2)
        await db_session.flush()
        db_session.add(m3)
        await db_session.flush()
        await db_session.commit()

        ordered = (
            await db_session.scalars(
                select(Message)
                .where(Message.conversation_id == conversation.id)
                .order_by(Message.sequence.asc())
            )
        ).all()

        assert [msg.content for msg in ordered] == ["First", "Second", "Third"]
        assert ordered[0].sequence < ordered[1].sequence < ordered[2].sequence
        assert ordered[0].is_stopped is False
        assert ordered[0].created_at <= ordered[1].created_at <= ordered[2].created_at

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("temperature", -0.1),
            ("temperature", 2.1),
            ("theme_mode", "sepia"),
        ],
    )
    async def test_user_settings_check_constraints_enforced(
        self,
        db_session: AsyncSession,
        field: str,
        value: float | str,
    ) -> None:
        """PostgreSQL rejects out-of-range temperature and invalid theme_mode."""
        user = User(
            email=f"check-{field}-{value}@example.com",
            username="Checker",
            hashed_password="pw",
        )
        db_session.add(user)
        await db_session.flush()

        kwargs: dict[str, object] = {"user_id": user.id, field: value}
        db_session.add(UserSettings(**kwargs))
        with pytest.raises(IntegrityError):
            await db_session.flush()
        await db_session.rollback()

    async def test_message_check_constraints_enforced(self, db_session: AsyncSession) -> None:
        """PostgreSQL rejects invalid message roles and invalid feedback values."""
        user = User(email="msgcheck@example.com", username="MsgCheck", hashed_password="pw")
        conv = Conversation(user=user)
        db_session.add_all([user, conv])
        await db_session.commit()
        conv_id = conv.id

        db_session.add(Message(conversation_id=conv_id, role="invalid", content="bad"))
        with pytest.raises(IntegrityError):
            await db_session.flush()
        await db_session.rollback()

        db_session.add(
            Message(conversation_id=conv_id, role="assistant", content="ok", feedback="meh")
        )
        with pytest.raises(IntegrityError):
            await db_session.flush()
        await db_session.rollback()

    async def test_on_delete_cascade_user_removes_settings_conversations_and_messages(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Deleting a User via SQL DELETE cascades to UserSettings, Conversation, and Message."""
        user = User(email="cascade@example.com", username="Cascade", hashed_password="pw")
        settings = UserSettings(user=user)
        conv = Conversation(user=user, title="To Delete")
        msg = Message(conversation=conv, role="user", content="Bye")
        db_session.add_all([user, settings, conv, msg])
        await db_session.commit()

        await db_session.execute(text("DELETE FROM users WHERE id = :uid"), {"uid": user.id})
        await db_session.commit()

        assert await db_session.scalar(select(func.count(User.id))) == 0
        assert await db_session.scalar(select(func.count(UserSettings.id))) == 0
        assert await db_session.scalar(select(func.count(Conversation.id))) == 0
        assert await db_session.scalar(select(func.count(Message.id))) == 0

    async def test_seed_database_idempotent_in_postgres(self, db_session: AsyncSession) -> None:
        """Running seed_database twice creates 1 demo user/conv and 0 duplicates."""
        first = await seed_database(db_session)
        await db_session.commit()
        assert first == {
            "user_created": True,
            "settings_created": True,
            "conversation_created": True,
            "messages_created": 2,
        }

        second = await seed_database(db_session)
        await db_session.commit()
        assert second == {
            "user_created": False,
            "settings_created": False,
            "conversation_created": False,
            "messages_created": 0,
        }

        assert await db_session.scalar(select(func.count(User.id))) == 1
        assert await db_session.scalar(select(func.count(UserSettings.id))) == 1
        assert await db_session.scalar(select(func.count(Conversation.id))) == 1
        assert await db_session.scalar(select(func.count(Message.id))) == 2

        demo_user = await db_session.scalar(select(User).where(User.email == DEMO_EMAIL))
        assert demo_user is not None
        demo_conv = await db_session.scalar(
            select(Conversation).where(Conversation.user_id == demo_user.id)
        )
        assert demo_conv is not None
        assert demo_conv.title == DEMO_CONVERSATION_TITLE

        messages = (
            await db_session.scalars(
                select(Message)
                .where(Message.conversation_id == demo_conv.id)
                .order_by(Message.sequence.asc())
            )
        ).all()
        assert [m.role for m in messages] == ["user", "assistant"]
        assert messages[0].sequence < messages[1].sequence
        rich_blocks = messages[1].rich_blocks
        assert rich_blocks is not None
        assert [b["type"] for b in rich_blocks] == ["chart", "image", "choices"]
        svg = rich_blocks[1]["payload"]["svg"]
        assert svg.startswith("<svg ")
        assert "<script" not in svg.lower()
        assert len(rich_blocks[2]["payload"]["items"]) == 3
