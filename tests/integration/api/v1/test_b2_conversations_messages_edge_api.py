"""Phase B2 edge integration tests for conversations search, export, and messages."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings
from app.core.security import InMemoryTokenRevocationStore, get_token_revocation_store
from app.db.session import get_db_session
from app.main import create_app
from app.models import Base, Conversation, Message


def _test_db_urls() -> tuple[str, str, str]:
    """Derive test database URL and admin DSN from configured ``DATABASE_URL``."""
    base_url = get_settings().DATABASE_URL
    parsed = urlparse(base_url)
    test_db_name = f"{parsed.path.lstrip('/')}_test"
    test_url = parsed._replace(path=f"/{test_db_name}").geturl()
    admin_dsn = parsed._replace(scheme="postgresql", path="/postgres").geturl()
    return test_url, admin_dsn, test_db_name


async def _ensure_test_database_exists() -> str:
    """Create the ``*_test`` database if absent and return its asyncpg URL."""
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
    """Create clean schema in ``chatgpt_clone_test`` for the test module."""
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
async def api_client(
    pg_engine: AsyncEngine,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]]]:
    """Yield an ``httpx.AsyncClient`` wired to PostgreSQL test session and MockLLMProvider."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="b2-edge-integration-secret-32chars",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
    )
    revocation_store = InMemoryTokenRevocationStore()

    async def _override_db_session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    test_app: FastAPI = create_app(settings=test_settings)
    test_app.dependency_overrides[get_db_session] = _override_db_session
    test_app.dependency_overrides[get_settings] = lambda: test_settings
    test_app.dependency_overrides[get_token_revocation_store] = lambda: revocation_store

    transport = httpx.ASGITransport(app=test_app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            yield client, session_factory
    finally:
        test_app.dependency_overrides.clear()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


async def _register_user(
    client: httpx.AsyncClient,
    *,
    email: str = "b2-edge@example.com",
) -> tuple[uuid.UUID, dict[str, str]]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": "B2Edge",
            "password": "StrongPassword123!",
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    return uuid.UUID(body["user"]["id"]), {"Authorization": f"Bearer {body['access_token']}"}


class TestB2ConversationsAndMessagesEdgeAPI:
    """Phase B2 edge-case integration tests for filtering, export, and ordering."""

    async def test_conversations_combined_filters_invalid_params_and_missing_uuid_404(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Combined ``q``/``from``/``to``, invalid query bounds (422), and missing UUID (404)."""
        client, session_factory = api_client
        _uid, headers = await _register_user(client)

        c_match = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Redis Caching Plan"},
            )
        ).json()
        c_old = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Redis Legacy Plan"},
            )
        ).json()

        now = datetime.now(UTC)
        old_dt = now - timedelta(days=5)
        async with session_factory() as session:
            await session.execute(
                update(Conversation)
                .where(Conversation.id == uuid.UUID(c_old["id"]))
                .values(updated_at=old_dt)
            )
            await session.commit()

        today = now.date().isoformat()
        combined = await client.get(
            "/api/v1/conversations",
            headers=headers,
            params={"q": "redis", "from": today, "to": today, "limit": 10, "offset": 0},
        )
        assert combined.status_code == 200
        assert combined.json()["total"] == 1
        assert [c["id"] for c in combined.json()["items"]] == [c_match["id"]]

        # Whitespace-only q acts as unfiltered
        ws_q = await client.get(
            "/api/v1/conversations",
            headers=headers,
            params={"q": "   "},
        )
        assert ws_q.status_code == 200
        assert ws_q.json()["total"] == 2

        # from > to yields empty paginated result
        inverted_dates = await client.get(
            "/api/v1/conversations",
            headers=headers,
            params={"from": today, "to": old_dt.date().isoformat()},
        )
        assert inverted_dates.status_code == 200
        assert inverted_dates.json()["total"] == 0
        assert inverted_dates.json()["items"] == []

        # Invalid query parameters -> 422 VALIDATION_ERROR
        for bad_params in (
            {"from": "not-a-date"},
            {"to": "2026-99-99"},
            {"limit": 0},
            {"limit": 101},
            {"offset": -1},
        ):
            bad_resp = await client.get(
                "/api/v1/conversations",
                headers=headers,
                params=bad_params,
            )
            assert bad_resp.status_code == 422
            assert bad_resp.json()["code"] == "VALIDATION_ERROR"

        # Same-user non-existent UUID -> 404 NOT_FOUND across all single-thread endpoints
        missing_id = uuid.uuid4()
        for method, path in (
            ("GET", f"/api/v1/conversations/{missing_id}"),
            ("PATCH", f"/api/v1/conversations/{missing_id}"),
            ("DELETE", f"/api/v1/conversations/{missing_id}"),
            ("GET", f"/api/v1/conversations/{missing_id}/export"),
        ):
            kwargs = {"json": {"title": "Nope"}} if method == "PATCH" else {}
            miss = await client.request(method, path, headers=headers, **kwargs)
            assert miss.status_code == 404
            assert miss.json()["code"] == "NOT_FOUND"

    async def test_export_rich_blocks_thinking_stopped_empty_and_empty_thread(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Export handles chart/image/choices, thinking, stopped empty output, and 0 msgs."""
        client, session_factory = api_client
        _uid, headers = await _register_user(client, email="export-rich@example.com")

        empty_conv = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Empty Thread"},
            )
        ).json()
        rich_conv = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Rich Export Demo"},
            )
        ).json()
        rich_id = uuid.UUID(rich_conv["id"])

        async with session_factory() as session:
            for msg in (
                Message(conversation_id=rich_id, role="user", content="Generate report"),
                Message(
                    conversation_id=rich_id,
                    role="assistant",
                    content="Report ready.",
                    thinking="Checked telemetry metrics.",
                    rich_blocks=[
                        {
                            "type": "chart",
                            "payload": {
                                "chart_type": "bar",
                                "title": "Throughput",
                                "x_key": "step",
                                "series": [{"key": "tps", "label": "TPS"}],
                                "data": [{"step": "Run1", "tps": 110}],
                            },
                        },
                        {
                            "type": "image",
                            "payload": {
                                "svg": "<svg><rect width='10' height='10'/></svg>",
                                "url": "/assets/diagram.png",
                                "alt": "Flow Diagram",
                                "caption": "Pipeline",
                            },
                        },
                        {
                            "type": "choices",
                            "payload": {
                                "items": [
                                    {"id": "c1", "label": "Drill down", "prompt": "Drill down"}
                                ]
                            },
                        },
                    ],
                ),
                Message(
                    conversation_id=rich_id,
                    role="assistant",
                    content="",
                    is_stopped=True,
                ),
            ):
                session.add(msg)
                await session.flush()
            await session.commit()

        empty_md = await client.get(
            f"/api/v1/conversations/{empty_conv['id']}/export",
            headers=headers,
            params={"format": "md"},
        )
        assert empty_md.status_code == 200
        assert "*No messages in this conversation.*" in empty_md.text

        rich_md = await client.get(
            f"/api/v1/conversations/{rich_id}/export",
            headers=headers,
            params={"format": "md"},
        )
        assert rich_md.status_code == 200
        assert "<summary>Thinking</summary>" in rich_md.text
        assert "Checked telemetry metrics." in rich_md.text
        assert "### Chart: Throughput (bar)" in rich_md.text
        assert "### Image: Flow Diagram" in rich_md.text
        assert "![Flow Diagram](/assets/diagram.png)" in rich_md.text
        assert "Inline SVG diagram included" in rich_md.text
        assert "### Suggested Follow-ups" in rich_md.text
        assert "[stopped]" in rich_md.text
        assert "*[Generation stopped before output]*" in rich_md.text

        rich_json = await client.get(
            f"/api/v1/conversations/{rich_id}/export",
            headers=headers,
            params={"format": "json"},
        )
        assert rich_json.status_code == 200
        exported = rich_json.json()
        assert len(exported["messages"]) == 3
        assert exported["messages"][1]["thinking"] == "Checked telemetry metrics."
        assert [b["type"] for b in exported["messages"][1]["rich_blocks"]] == [
            "chart",
            "image",
            "choices",
        ]
        assert exported["messages"][2]["is_stopped"] is True
        assert exported["messages"][2]["content"] == ""

    async def test_export_sanitizes_unicode_and_unsafe_title_in_content_disposition(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Titles with quotes, slashes, or non-ASCII produce safe attachment filenames."""
        client, _factory = api_client
        _uid, headers = await _register_user(client, email="filename@example.com")

        unsafe = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": 'Q1 "Summary"/../../Report 🚀'},
            )
        ).json()
        resp = await client.get(
            f"/api/v1/conversations/{unsafe['id']}/export",
            headers=headers,
        )
        assert resp.status_code == 200
        disposition = resp.headers["content-disposition"]
        assert disposition.startswith('attachment; filename="')
        assert disposition.endswith('.md"')
        assert "/" not in disposition
        assert ".." not in disposition

        unicode_only = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "日本語チャット"},
            )
        ).json()
        resp2 = await client.get(
            f"/api/v1/conversations/{unicode_only['id']}/export",
            headers=headers,
            params={"format": "json"},
        )
        assert resp2.status_code == 200
        assert resp2.headers["content-disposition"] == 'attachment; filename="conversation.json"'

    async def test_chat_turn_bumps_updated_at_and_reorders_conversations_list(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Persisting a chat message advances ``updated_at`` and moves thread to top."""
        client, session_factory = api_client
        _uid, headers = await _register_user(client, email="bump@example.com")

        older = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Older Thread"},
            )
        ).json()
        newer = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Newer Thread"},
            )
        ).json()

        async with session_factory() as session:
            await session.execute(
                update(Conversation)
                .where(Conversation.id == uuid.UUID(older["id"]))
                .values(updated_at=datetime.now(UTC) - timedelta(days=2))
            )
            await session.commit()

        before_list = await client.get("/api/v1/conversations", headers=headers)
        assert [c["id"] for c in before_list.json()["items"]] == [newer["id"], older["id"]]

        turn = await client.post(
            f"/api/v1/conversations/{older['id']}/messages",
            headers=headers,
            json={"content": "Wake up older thread"},
        )
        assert turn.status_code == 200

        after_list = await client.get("/api/v1/conversations", headers=headers)
        assert [c["id"] for c in after_list.json()["items"]] == [older["id"], newer["id"]]

    async def test_empty_messages_list_and_user_message_feedback(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Empty thread returns 0 messages; feedback works on user messages and rejects system."""
        client, session_factory = api_client
        uid, headers = await _register_user(client, email="msg-edge@example.com")
        conv = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Empty Messages"},
            )
        ).json()
        conv_id = uuid.UUID(conv["id"])

        empty_msgs = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
        )
        assert empty_msgs.status_code == 200
        assert empty_msgs.json() == {"items": [], "total": 0, "limit": 100, "offset": 0}

        turn = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Hello"},
        )
        assert turn.status_code == 200
        user_msg_id = turn.json()["user_message"]["id"]

        fb_up = await client.patch(
            f"/api/v1/conversations/{conv_id}/messages/{user_msg_id}/feedback",
            headers=headers,
            json={"feedback": "up"},
        )
        assert fb_up.status_code == 200
        assert fb_up.json()["feedback"] == "up"

        async with session_factory() as session:
            sys_msg = Message(
                conversation_id=conv_id,
                role="system",
                content="hidden system row",
            )
            session.add(sys_msg)
            await session.commit()
            sys_id = sys_msg.id

        sys_fb = await client.patch(
            f"/api/v1/conversations/{conv_id}/messages/{sys_id}/feedback",
            headers=headers,
            json={"feedback": "down"},
        )
        assert sys_fb.status_code == 404
        assert sys_fb.json()["code"] == "NOT_FOUND"
        del uid
