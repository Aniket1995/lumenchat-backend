"""PostgreSQL 16 integration tests for ``MessageRepository`` sequence truncation."""

from __future__ import annotations

from collections.abc import AsyncIterator
from urllib.parse import urlparse

import asyncpg
import pytest_asyncio
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings
from app.models import Base, Conversation, Message, User
from app.repositories.message_repository import MessageRepository


def _test_db_urls() -> tuple[str, str, str]:
    """Derive test DB URL and admin DB DSN from configured ``DATABASE_URL``."""
    base_url = get_settings().DATABASE_URL
    parsed = urlparse(base_url)
    test_db_name = f"{parsed.path.lstrip('/')}_test"
    test_url = parsed._replace(path=f"/{test_db_name}").geturl()
    admin_dsn = parsed._replace(scheme="postgresql", path="/postgres").geturl()
    return test_url, admin_dsn, test_db_name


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


class TestMessageTruncationPostgres:
    """Real PostgreSQL 16 verification of Edit/Regenerate truncation primitives."""

    async def test_truncate_from_sequence_and_preceding_user_postgres(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Verifies real PostgreSQL truncation and preceding-user lookup."""
        owner = User(
            email="alice@example.com",
            username="Alice",
            hashed_password="hashed-password",
        )
        stranger = User(
            email="stranger@example.com",
            username="Stranger",
            hashed_password="hashed-password",
        )
        db_session.add_all([owner, stranger])
        await db_session.flush()

        conv = Conversation(user_id=owner.id, title="Branching")
        db_session.add(conv)
        await db_session.flush()

        repo = MessageRepository(db_session)
        u1 = await repo.create_message(conv.id, role="user", content="Q1", user_id=owner.id)
        t1 = await repo.create_message(conv.id, role="tool", content="T1", user_id=owner.id)
        a1 = await repo.create_message(conv.id, role="assistant", content="A1", user_id=owner.id)
        u2 = await repo.create_message(conv.id, role="user", content="Q2", user_id=owner.id)
        a2 = await repo.create_message(conv.id, role="assistant", content="A2", user_id=owner.id)

        # Preceding user message checks
        prev_for_a2 = await repo.get_preceding_user_message(
            conv.id,
            a2.sequence,
            user_id=owner.id,
        )
        assert prev_for_a2 is not None
        assert prev_for_a2.id == u2.id

        prev_for_a1 = await repo.get_preceding_user_message(
            conv.id,
            a1.sequence,
            user_id=owner.id,
        )
        assert prev_for_a1 is not None
        assert prev_for_a1.id == u1.id

        assert (
            await repo.get_preceding_user_message(conv.id, u1.sequence, user_id=owner.id)
            is None
        )

        # Cross-user truncate attempt deletes 0 rows
        cross_deleted = await repo.truncate_from_sequence(
            conv.id,
            u1.sequence,
            user_id=stranger.id,
        )
        assert cross_deleted == 0

        # Owner truncates from u2.sequence -> deletes u2 and a2, preserves u1, t1, a1
        deleted = await repo.truncate_from_sequence(
            conv.id,
            u2.sequence,
            user_id=owner.id,
        )
        assert deleted == 2
        await db_session.commit()

        remaining = list(
            (
                await db_session.scalars(
                    select(Message)
                    .where(Message.conversation_id == conv.id)
                    .order_by(Message.sequence.asc())
                )
            ).all()
        )
        assert [m.id for m in remaining] == [u1.id, t1.id, a1.id]
