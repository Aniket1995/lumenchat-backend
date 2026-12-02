"""End-to-end integration tests for ``/api/v1/conversations`` against PostgreSQL 16."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select, text, update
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
    """Yield an ``httpx.AsyncClient`` wired to PostgreSQL test session."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="conversations-integration-secret-32chars",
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


async def _register_and_auth_headers(
    client: httpx.AsyncClient,
    *,
    email: str = "alice@example.com",
    username: str = "Alice",
) -> tuple[str, dict[str, str]]:
    """Register a test user and return ``(user_id, Authorization headers)``."""
    response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": username,
            "password": "StrongPassword123!",
        },
    )
    assert response.status_code == 201
    body = response.json()
    return body["user"]["id"], {"Authorization": f"Bearer {body['access_token']}"}


class TestConversationsAPIIntegration:
    """Full HTTP + PostgreSQL integration tests for ``/api/v1/conversations``."""

    async def test_unauthenticated_requests_return_401(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """All conversation endpoints require a valid Bearer JWT."""
        client, _factory = api_client
        cid = str(uuid.uuid4())

        for method, path in [
            ("GET", "/api/v1/conversations"),
            ("POST", "/api/v1/conversations"),
            ("GET", f"/api/v1/conversations/{cid}"),
            ("PATCH", f"/api/v1/conversations/{cid}"),
            ("DELETE", f"/api/v1/conversations/{cid}"),
            ("GET", f"/api/v1/conversations/{cid}/export"),
        ]:
            resp = await client.request(method, path)
            assert resp.status_code == 401
            assert resp.json()["code"] == "UNAUTHORIZED"

    async def test_create_get_patch_and_delete_cascade(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Verifies POST defaults, GET, PATCH rename/pin/model, and DELETE cascade."""
        client, session_factory = api_client
        user_id, headers = await _register_and_auth_headers(client)

        # Update user settings default_model to confirm POST inherits it
        settings_patch = await client.patch(
            "/api/v1/settings",
            headers=headers,
            json={"default_model": "gemma4:e4b"},
        )
        assert settings_patch.status_code == 200

        # Create with omitted body fields -> defaults to "New Chat" + settings.default_model
        create_default = await client.post("/api/v1/conversations", headers=headers, json={})
        assert create_default.status_code == 201
        conv = create_default.json()
        assert conv["user_id"] == user_id
        assert conv["title"] == "New Chat"
        assert conv["model"] == "gemma4:e4b"
        assert conv["is_pinned"] is False
        conv_id = uuid.UUID(conv["id"])

        # Create with blank title -> falls back to "New Chat"
        create_blank = await client.post(
            "/api/v1/conversations",
            headers=headers,
            json={"title": "   ", "model": "gemma4:e2b"},
        )
        assert create_blank.status_code == 201
        assert create_blank.json()["title"] == "New Chat"
        assert create_blank.json()["model"] == "gemma4:e2b"

        # Seed a message into conv_id so we can verify CASCADE delete later
        async with session_factory() as session:
            session.add(
                Message(
                    conversation_id=conv_id,
                    role="user",
                    content="Will be cascaded",
                )
            )
            await session.commit()

        # GET single
        get_resp = await client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
        assert get_resp.status_code == 200
        assert get_resp.json()["id"] == str(conv_id)

        # PATCH rename, pin, and model
        patch_resp = await client.patch(
            f"/api/v1/conversations/{conv_id}",
            headers=headers,
            json={"title": "Pinned Architecture", "is_pinned": True, "model": "gemma4:e2b"},
        )
        assert patch_resp.status_code == 200
        patched = patch_resp.json()
        assert patched["title"] == "Pinned Architecture"
        assert patched["is_pinned"] is True
        assert patched["model"] == "gemma4:e2b"

        # PATCH invalid payload -> 422
        bad_patch = await client.patch(
            f"/api/v1/conversations/{conv_id}",
            headers=headers,
            json={"title": "   "},
        )
        assert bad_patch.status_code == 422
        assert bad_patch.json()["code"] == "VALIDATION_ERROR"

        # DELETE -> 204 and cascade-deletes messages
        del_resp = await client.delete(f"/api/v1/conversations/{conv_id}", headers=headers)
        assert del_resp.status_code == 204

        get_deleted = await client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
        assert get_deleted.status_code == 404

        async with session_factory() as session:
            remaining = list(
                (
                    await session.scalars(
                        select(Message).where(Message.conversation_id == conv_id)
                    )
                ).all()
            )
            assert remaining == []

    async def test_list_sorting_keyword_search_date_filter_and_pagination(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Verifies pinned-first sorting, ``q`` literal ILIKE, ``from``/``to``, and paging."""
        client, session_factory = api_client
        _uid, headers = await _register_and_auth_headers(client)

        c1 = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Old 100% SQL Notes"},
            )
        ).json()
        c2 = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Pinned Strategy"},
            )
        ).json()
        c3 = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Today Python Notes"},
            )
        ).json()

        # Pin c2 and assign deterministic updated_at timestamps across 3 days
        await client.patch(
            f"/api/v1/conversations/{c2['id']}",
            headers=headers,
            json={"is_pinned": True},
        )
        now = datetime.now(UTC)
        yesterday = now - timedelta(days=1)
        three_days_ago = now - timedelta(days=3)

        async with session_factory() as session:
            await session.execute(
                update(Conversation)
                .where(Conversation.id == uuid.UUID(c1["id"]))
                .values(updated_at=three_days_ago)
            )
            await session.execute(
                update(Conversation)
                .where(Conversation.id == uuid.UUID(c2["id"]))
                .values(updated_at=yesterday)
            )
            await session.execute(
                update(Conversation)
                .where(Conversation.id == uuid.UUID(c3["id"]))
                .values(updated_at=now)
            )
            await session.commit()

        # Default list: pinned c2 first even though c3 is newer, then c3, then c1
        all_resp = await client.get("/api/v1/conversations", headers=headers)
        assert all_resp.status_code == 200
        all_body = all_resp.json()
        assert all_body["total"] == 3
        assert [item["id"] for item in all_body["items"]] == [c2["id"], c3["id"], c1["id"]]

        # Pagination: limit=1, offset=1
        page_resp = await client.get(
            "/api/v1/conversations",
            headers=headers,
            params={"limit": 1, "offset": 1},
        )
        assert page_resp.status_code == 200
        assert page_resp.json()["total"] == 3
        assert [item["id"] for item in page_resp.json()["items"]] == [c3["id"]]

        # Keyword search `q` with literal `%` (must NOT act as wildcard matching all)
        pct_resp = await client.get(
            "/api/v1/conversations",
            headers=headers,
            params={"q": "100%"},
        )
        assert pct_resp.status_code == 200
        assert [item["id"] for item in pct_resp.json()["items"]] == [c1["id"]]

        # Case-insensitive keyword search
        notes_resp = await client.get(
            "/api/v1/conversations",
            headers=headers,
            params={"q": "notes"},
        )
        assert notes_resp.status_code == 200
        assert [item["id"] for item in notes_resp.json()["items"]] == [c3["id"], c1["id"]]

        # Inclusive `from` / `to` date boundaries (UTC)
        date_only_yesterday = yesterday.date().isoformat()
        date_only_today = now.date().isoformat()

        from_yesterday = await client.get(
            "/api/v1/conversations",
            headers=headers,
            params={"from": date_only_yesterday, "to": date_only_today},
        )
        assert from_yesterday.status_code == 200
        assert [item["id"] for item in from_yesterday.json()["items"]] == [c2["id"], c3["id"]]

        only_old = await client.get(
            "/api/v1/conversations",
            headers=headers,
            params={"to": (now - timedelta(days=2)).date().isoformat()},
        )
        assert only_old.status_code == 200
        assert [item["id"] for item in only_old.json()["items"]] == [c1["id"]]

    async def test_cross_user_isolation_returns_404(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """User B receives ``404`` for GET/PATCH/DELETE/export on User A's thread."""
        client, _factory = api_client
        _uid_a, headers_a = await _register_and_auth_headers(
            client,
            email="owner@example.com",
            username="Owner",
        )
        _uid_b, headers_b = await _register_and_auth_headers(
            client,
            email="other@example.com",
            username="Other",
        )

        created = await client.post(
            "/api/v1/conversations",
            headers=headers_a,
            json={"title": "Private Thread"},
        )
        assert created.status_code == 201
        conv_id = created.json()["id"]

        # User B's list does not include User A's thread
        list_b = await client.get("/api/v1/conversations", headers=headers_b)
        assert list_b.status_code == 200
        assert list_b.json()["total"] == 0

        for method, path, kwargs in [
            ("GET", f"/api/v1/conversations/{conv_id}", {}),
            ("PATCH", f"/api/v1/conversations/{conv_id}", {"json": {"title": "Hijack"}}),
            ("DELETE", f"/api/v1/conversations/{conv_id}", {}),
            ("GET", f"/api/v1/conversations/{conv_id}/export", {"params": {"format": "md"}}),
        ]:
            resp = await client.request(method, path, headers=headers_b, **kwargs)
            assert resp.status_code == 404
            assert resp.json()["code"] == "NOT_FOUND"

    async def test_export_markdown_json_and_invalid_format(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Verifies ``.md``/``.json`` export headers, ordering, and ``422`` format."""
        client, session_factory = api_client
        _uid, headers = await _register_and_auth_headers(client)

        created = await client.post(
            "/api/v1/conversations",
            headers=headers,
            json={"title": "Architecture Review"},
        )
        assert created.status_code == 201
        conv_id = uuid.UUID(created.json()["id"])

        async with session_factory() as session:
            # Insert system + user + tool + assistant messages in order
            for msg in [
                Message(conversation_id=conv_id, role="system", content="Internal prompt"),
                Message(conversation_id=conv_id, role="user", content="Explain caching."),
                Message(conversation_id=conv_id, role="tool", content='{"ok": true}'),
                Message(
                    conversation_id=conv_id,
                    role="assistant",
                    content="We use Redis 7 with TTLCache fallback.",
                    rich_blocks=[
                        {
                            "type": "choices",
                            "payload": {
                                "items": [
                                    {
                                        "id": "c1",
                                        "label": "Show TTLs",
                                        "prompt": "What are the cache TTLs?",
                                    }
                                ]
                            },
                        }
                    ],
                ),
            ]:
                session.add(msg)
                await session.flush()
            await session.commit()

        # Default format (md)
        md_resp = await client.get(
            f"/api/v1/conversations/{conv_id}/export",
            headers=headers,
        )
        assert md_resp.status_code == 200
        assert md_resp.headers["content-type"].startswith("text/markdown")
        assert (
            md_resp.headers["content-disposition"]
            == 'attachment; filename="architecture-review.md"'
        )
        assert "# Architecture Review" in md_resp.text
        assert "Explain caching." in md_resp.text
        assert "We use Redis 7 with TTLCache fallback." in md_resp.text
        assert "Internal prompt" not in md_resp.text

        # JSON format
        json_resp = await client.get(
            f"/api/v1/conversations/{conv_id}/export",
            headers=headers,
            params={"format": "json"},
        )
        assert json_resp.status_code == 200
        assert json_resp.headers["content-type"].startswith("application/json")
        assert (
            json_resp.headers["content-disposition"]
            == 'attachment; filename="architecture-review.json"'
        )
        exported = json_resp.json()
        assert exported["title"] == "Architecture Review"
        assert [m["role"] for m in exported["messages"]] == ["user", "assistant"]
        assert exported["messages"][0]["sequence"] < exported["messages"][1]["sequence"]

        # Invalid format -> 422 envelope
        bad_resp = await client.get(
            f"/api/v1/conversations/{conv_id}/export",
            headers=headers,
            params={"format": "xml"},
        )
        assert bad_resp.status_code == 422
        assert bad_resp.json()["code"] == "VALIDATION_ERROR"
