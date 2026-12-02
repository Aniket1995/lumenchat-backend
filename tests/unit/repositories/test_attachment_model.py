"""Unit tests for the ``Attachment`` ORM model, constraints, ordering, and cascades."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy import CheckConstraint, delete, event, select, text
from sqlalchemy.dialects import sqlite
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import selectinload
from sqlalchemy.schema import CreateIndex, CreateTable

from app.models import Attachment, Base, Conversation, Message, User


async def _create_sqlite_schema(engine: AsyncEngine) -> None:
    """Create all ORM tables and indexes in SQLite for isolated unit tests.

    WHY: Production models use PostgreSQL ``clock_timestamp()`` server defaults
    which SQLite rejects in DDL; rewriting that token to ``CURRENT_TIMESTAMP``
    locally lets us exercise real SQLite CHECK constraints and FK cascades
    without requiring a running PostgreSQL server in unit tests.
    """
    sqlite_dialect = sqlite.dialect()
    async with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            ddl = str(CreateTable(table).compile(dialect=sqlite_dialect)).replace(
                "DEFAULT (clock_timestamp())",
                "DEFAULT CURRENT_TIMESTAMP",
            )
            await conn.execute(text(ddl))
            for index in table.indexes:
                # WHY: Skip PostgreSQL-specific expression/ordering indexes that
                # are unrelated to attachment model tests and fail on SQLite DDL.
                if table.name == "conversations":
                    continue
                index_ddl = str(CreateIndex(index).compile(dialect=sqlite_dialect))
                await conn.execute(text(index_ddl))


@pytest_asyncio.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    """Provide an isolated in-memory SQLite ``AsyncSession`` with FK cascades on."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_conn: object, _record: object) -> None:
        cursor = dbapi_conn.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    await _create_sqlite_schema(engine)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with factory() as session:
            yield session
    finally:
        await engine.dispose()


async def _seed_user_conv_msg(
    session: AsyncSession,
    *,
    email_prefix: str = "user",
) -> tuple[User, Conversation, Message]:
    """Create and flush a ``User``, ``Conversation``, and ``Message`` hierarchy."""
    user = User(
        email=f"{email_prefix}-{uuid.uuid4()}@example.com",
        username="Tester",
        hashed_password="hashed-password",
    )
    session.add(user)
    await session.flush()

    conv = Conversation(user_id=user.id, title="Attachment Thread", model="gemma4:e2b")
    session.add(conv)
    await session.flush()

    msg = Message(
        conversation_id=conv.id,
        sequence=1,
        role="user",
        content="Analyze these files",
    )
    session.add(msg)
    await session.flush()
    return user, conv, msg


class TestAttachmentMetadata:
    """Verify ``Attachment`` schema constraints, indexes, FKs, and relationships."""

    def test_table_constraints_indexes_and_relationship_config(self) -> None:
        """Table defines expected FKs, check constraint, unique key, and indexes."""
        table = Attachment.__table__

        checks = {
            c.name: str(c.sqltext)
            for c in table.constraints
            if isinstance(c, CheckConstraint)
        }
        assert "ck_attachments_kind_valid" in checks
        assert "image" in checks["ck_attachments_kind_valid"]
        assert "pdf" in checks["ck_attachments_kind_valid"]

        fks = {fk.parent.name: fk for fk in table.foreign_keys}
        assert fks["user_id"].target_fullname == "users.id"
        assert fks["user_id"].ondelete == "CASCADE"
        assert fks["conversation_id"].target_fullname == "conversations.id"
        assert fks["conversation_id"].ondelete == "CASCADE"
        assert fks["message_id"].target_fullname == "messages.id"
        assert fks["message_id"].ondelete == "CASCADE"

        assert table.c.conversation_id.nullable is True
        assert table.c.message_id.nullable is True
        assert table.c.user_id.nullable is False

        unique_names = {c.name for c in table.constraints}
        assert "uq_attachments_storage_key" in unique_names

        index_names = {idx.name for idx in table.indexes}
        assert {
            "ix_attachments_message_created",
            "ix_attachments_user_created",
            "ix_attachments_conversation_id",
            "ix_attachments_conv_user_storage",
            "ix_attachments_user_unlinked_created",
        }.issubset(index_names)

        msg_rel = Message.__mapper__.relationships["attachments"]
        assert "delete-orphan" in msg_rel.cascade
        assert msg_rel.passive_deletes is True
        assert msg_rel.back_populates == "message"


class TestAttachmentPersistence:
    """Verify ``Attachment`` persistence, constraints, ordering, and cascades."""

    async def test_create_image_pdf_and_staged_attachments(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Persists image, PDF, and staged attachments and enforces unique storage_key."""
        user, conv, msg = await _seed_user_conv_msg(db_session)

        img = Attachment(
            user_id=user.id,
            conversation_id=conv.id,
            message_id=msg.id,
            kind="image",
            filename="diagram.png",
            mime_type="image/png",
            size_bytes=2048,
            storage_key=f"u/{user.id}/diagram.png",
            width=800,
            height=600,
        )
        pdf = Attachment(
            user_id=user.id,
            conversation_id=conv.id,
            message_id=msg.id,
            kind="pdf",
            filename="spec.pdf",
            mime_type="application/pdf",
            size_bytes=4096,
            storage_key=f"u/{user.id}/spec.pdf",
            page_count=3,
            extracted_text="Architecture summary",
        )
        staged = Attachment(
            user_id=user.id,
            conversation_id=None,
            message_id=None,
            kind="image",
            filename="staged.webp",
            mime_type="image/webp",
            size_bytes=512,
            storage_key=f"u/{user.id}/staged.webp",
            width=128,
            height=128,
        )
        db_session.add_all([img, pdf, staged])
        await db_session.commit()

        fetched = await db_session.scalar(select(Attachment).where(Attachment.id == pdf.id))
        assert fetched is not None
        assert fetched.kind == "pdf"
        assert fetched.page_count == 3
        assert fetched.extracted_text == "Architecture summary"
        assert fetched.created_at is not None

        duplicate = Attachment(
            user_id=user.id,
            kind="image",
            filename="dup.png",
            mime_type="image/png",
            size_bytes=100,
            storage_key=img.storage_key,
        )
        db_session.add(duplicate)
        with pytest.raises(IntegrityError):
            await db_session.flush()
        await db_session.rollback()

    async def test_kind_check_constraint_rejects_invalid_kind(
        self,
        db_session: AsyncSession,
    ) -> None:
        """``ck_attachments_kind_valid`` rejects kinds outside ``('image', 'pdf')``."""
        user, _, _ = await _seed_user_conv_msg(db_session)
        invalid = Attachment(
            user_id=user.id,
            kind="video",
            filename="clip.mp4",
            mime_type="video/mp4",
            size_bytes=1024,
            storage_key=f"u/{user.id}/clip.mp4",
        )
        db_session.add(invalid)
        with pytest.raises(IntegrityError):
            await db_session.flush()
        await db_session.rollback()

    async def test_message_attachments_ordered_by_created_at_asc(
        self,
        db_session: AsyncSession,
    ) -> None:
        """``Message.attachments`` returns attachments ordered by ``created_at ASC``."""
        user, conv, msg = await _seed_user_conv_msg(db_session)
        base_time = datetime(2026, 12, 2, 10, 0, 0, tzinfo=UTC)

        # Insert out of chronological order to verify relationship ORDER BY.
        a_third = Attachment(
            user_id=user.id,
            conversation_id=conv.id,
            message_id=msg.id,
            kind="pdf",
            filename="third.pdf",
            mime_type="application/pdf",
            size_bytes=300,
            storage_key=f"u/{user.id}/third.pdf",
            created_at=base_time + timedelta(seconds=20),
        )
        a_first = Attachment(
            user_id=user.id,
            conversation_id=conv.id,
            message_id=msg.id,
            kind="image",
            filename="first.png",
            mime_type="image/png",
            size_bytes=100,
            storage_key=f"u/{user.id}/first.png",
            created_at=base_time,
        )
        a_second = Attachment(
            user_id=user.id,
            conversation_id=conv.id,
            message_id=msg.id,
            kind="image",
            filename="second.jpg",
            mime_type="image/jpeg",
            size_bytes=200,
            storage_key=f"u/{user.id}/second.jpg",
            created_at=base_time + timedelta(seconds=10),
        )
        msg_id = msg.id
        db_session.add_all([a_third, a_first, a_second])
        await db_session.commit()
        db_session.expire_all()

        loaded_msg = await db_session.scalar(
            select(Message)
            .options(selectinload(Message.attachments))
            .where(Message.id == msg_id)
        )
        assert loaded_msg is not None
        assert [att.filename for att in loaded_msg.attachments] == [
            "first.png",
            "second.jpg",
            "third.pdf",
        ]

    async def test_on_delete_cascade_for_message_conversation_and_user(
        self,
        db_session: AsyncSession,
    ) -> None:
        """Deleting Message, Conversation, or User cascades to linked attachments."""
        # 1. Message delete cascades to its attachments without deleting staged ones.
        user1, conv1, msg1 = await _seed_user_conv_msg(db_session, email_prefix="msg-cascade")
        att_msg = Attachment(
            user_id=user1.id,
            conversation_id=conv1.id,
            message_id=msg1.id,
            kind="image",
            filename="msg-bound.png",
            mime_type="image/png",
            size_bytes=100,
            storage_key=f"u/{user1.id}/msg-bound.png",
        )
        att_conv = Attachment(
            user_id=user1.id,
            conversation_id=conv1.id,
            message_id=None,
            kind="pdf",
            filename="conv-staged.pdf",
            mime_type="application/pdf",
            size_bytes=200,
            storage_key=f"u/{user1.id}/conv-staged.pdf",
        )
        att_user = Attachment(
            user_id=user1.id,
            conversation_id=None,
            message_id=None,
            kind="image",
            filename="user-staged.png",
            mime_type="image/png",
            size_bytes=300,
            storage_key=f"u/{user1.id}/user-staged.png",
        )
        db_session.add_all([att_msg, att_conv, att_user])
        await db_session.commit()

        await db_session.execute(delete(Message).where(Message.id == msg1.id))
        await db_session.commit()
        remaining = list(
            (await db_session.scalars(select(Attachment.id).where(Attachment.user_id == user1.id)))
            .all()
        )
        assert set(remaining) == {att_conv.id, att_user.id}

        # 2. Conversation delete cascades to conversation-scoped attachments.
        await db_session.execute(delete(Conversation).where(Conversation.id == conv1.id))
        await db_session.commit()
        remaining = list(
            (await db_session.scalars(select(Attachment.id).where(Attachment.user_id == user1.id)))
            .all()
        )
        assert remaining == [att_user.id]

        # 3. User delete cascades to all remaining attachments (staged and message-bound).
        await db_session.execute(delete(User).where(User.id == user1.id))
        await db_session.commit()
        remaining_after_user = list(
            (await db_session.scalars(select(Attachment.id).where(Attachment.user_id == user1.id)))
            .all()
        )
        assert remaining_after_user == []
