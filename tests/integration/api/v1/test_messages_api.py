"""End-to-end integration tests for message history, feedback, and truncation."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select, text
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
from app.models import Base, Conversation
from app.repositories.message_repository import MessageRepository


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
        JWT_SECRET_KEY="messages-integration-secret-32chars",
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
) -> tuple[uuid.UUID, dict[str, str]]:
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
    return uuid.UUID(body["user"]["id"]), {
        "Authorization": f"Bearer {body['access_token']}",
    }


async def _create_conversation(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    *,
    title: str = "Test Thread",
) -> uuid.UUID:
    """Create a conversation via API and return its UUID."""
    resp = await client.post(
        "/api/v1/conversations",
        headers=headers,
        json={"title": title},
    )
    assert resp.status_code == 201
    return uuid.UUID(resp.json()["id"])


class TestMessagesAPIIntegration:
    """Full HTTP + PostgreSQL integration tests for message history & feedback."""

    async def test_unauthenticated_requests_return_401(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Both message history and feedback endpoints require a valid Bearer JWT."""
        client, _factory = api_client
        cid = uuid.uuid4()
        mid = uuid.uuid4()

        get_resp = await client.get(f"/api/v1/conversations/{cid}/messages")
        assert get_resp.status_code == 401
        assert get_resp.json()["code"] == "UNAUTHORIZED"

        patch_resp = await client.patch(
            f"/api/v1/conversations/{cid}/messages/{mid}/feedback",
            json={"feedback": "up"},
        )
        assert patch_resp.status_code == 401
        assert patch_resp.json()["code"] == "UNAUTHORIZED"

    async def test_list_messages_pagination_sequence_order_and_hidden_roles(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Verifies ``sequence ASC`` order, ``tool``/``system`` filtering, and paging."""
        client, session_factory = api_client
        user_id, headers = await _register_and_auth_headers(client)
        conv_id = await _create_conversation(client, headers, title="Paged Chat")

        async with session_factory() as session:
            initial_conv = await session.scalar(
                select(Conversation).where(Conversation.id == conv_id)
            )
            assert initial_conv is not None
            initial_updated_at = initial_conv.updated_at

            repo = MessageRepository(session)
            await repo.create_message(
                conv_id,
                role="system",
                content="Internal system prompt",
                user_id=user_id,
            )
            u1 = await repo.create_message(
                conv_id,
                role="user",
                content="First question",
                user_id=user_id,
            )
            await repo.create_message(
                conv_id,
                role="tool",
                content='{"ok": true}',
                user_id=user_id,
            )
            a1 = await repo.create_message(
                conv_id,
                role="assistant",
                content="First answer",
                thinking="Reasoned briefly",
                rich_blocks=[
                    {
                        "type": "choices",
                        "payload": {
                            "items": [
                                {"id": "c1", "label": "Next", "prompt": "Tell me more"}
                            ]
                        },
                    }
                ],
                token_usage={"prompt_tokens": 12, "eval_tokens": 24},
                user_id=user_id,
            )
            u2 = await repo.create_message(
                conv_id,
                role="user",
                content="Second question",
                user_id=user_id,
            )
            a2 = await repo.create_message(
                conv_id,
                role="assistant",
                content="Partial answer",
                is_stopped=True,
                user_id=user_id,
            )
            await session.commit()

            refreshed_conv = await session.scalar(
                select(Conversation).where(Conversation.id == conv_id)
            )
            assert refreshed_conv is not None
            assert refreshed_conv.updated_at > initial_updated_at

        # Full visible list: excludes system & tool, preserves strict sequence ASC
        all_resp = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
        )
        assert all_resp.status_code == 200
        body = all_resp.json()
        assert body["total"] == 4
        assert body["limit"] == 100
        assert body["offset"] == 0
        assert [m["id"] for m in body["items"]] == [
            str(u1.id),
            str(a1.id),
            str(u2.id),
            str(a2.id),
        ]
        seqs = [m["sequence"] for m in body["items"]]
        assert seqs == sorted(seqs)
        assert len(set(seqs)) == 4
        assert body["items"][1]["thinking"] == "Reasoned briefly"
        assert body["items"][1]["rich_blocks"][0]["type"] == "choices"
        assert body["items"][1]["token_usage"] == {"prompt_tokens": 12, "eval_tokens": 24}
        assert body["items"][3]["is_stopped"] is True

        # Page 1 (limit=2, offset=0)
        page1 = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            params={"limit": 2, "offset": 0},
        )
        assert page1.status_code == 200
        assert page1.json()["total"] == 4
        assert [m["id"] for m in page1.json()["items"]] == [str(u1.id), str(a1.id)]

        # Page 2 (limit=2, offset=2)
        page2 = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            params={"limit": 2, "offset": 2},
        )
        assert page2.status_code == 200
        assert page2.json()["total"] == 4
        assert [m["id"] for m in page2.json()["items"]] == [str(u2.id), str(a2.id)]

        # Query validation errors -> 422
        bad_limit = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            params={"limit": 0},
        )
        assert bad_limit.status_code == 422
        assert bad_limit.json()["code"] == "VALIDATION_ERROR"

    async def test_feedback_persistence_clearing_and_errors(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Verifies ``up`` -> ``down`` -> ``null`` feedback lifecycle and 404/422 errors."""
        client, session_factory = api_client
        user_id, headers = await _register_and_auth_headers(client)
        conv_id = await _create_conversation(client, headers)
        other_conv_id = await _create_conversation(client, headers, title="Other")

        async with session_factory() as session:
            repo = MessageRepository(session)
            assistant_msg = await repo.create_message(
                conv_id,
                role="assistant",
                content="Helpful answer",
                user_id=user_id,
            )
            tool_msg = await repo.create_message(
                conv_id,
                role="tool",
                content='{"chart": true}',
                user_id=user_id,
            )
            await session.commit()

        feedback_url = f"/api/v1/conversations/{conv_id}/messages/{assistant_msg.id}/feedback"

        # Set "up"
        up_resp = await client.patch(feedback_url, headers=headers, json={"feedback": "up"})
        assert up_resp.status_code == 200
        assert up_resp.json()["feedback"] == "up"

        # Switch to "down"
        down_resp = await client.patch(feedback_url, headers=headers, json={"feedback": "down"})
        assert down_resp.status_code == 200
        assert down_resp.json()["feedback"] == "down"

        # Clear with explicit null
        clear_resp = await client.patch(feedback_url, headers=headers, json={"feedback": None})
        assert clear_resp.status_code == 200
        assert clear_resp.json()["feedback"] is None

        # Confirm persisted via GET /messages
        list_resp = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
        )
        assert list_resp.status_code == 200
        assert list_resp.json()["items"][0]["feedback"] is None

        # Invalid payloads -> 422
        for bad_payload in [{"feedback": "neutral"}, {}]:
            bad_resp = await client.patch(feedback_url, headers=headers, json=bad_payload)
            assert bad_resp.status_code == 422
            assert bad_resp.json()["code"] == "VALIDATION_ERROR"

        # Internal tool message -> 404
        tool_resp = await client.patch(
            f"/api/v1/conversations/{conv_id}/messages/{tool_msg.id}/feedback",
            headers=headers,
            json={"feedback": "up"},
        )
        assert tool_resp.status_code == 404
        assert tool_resp.json()["code"] == "NOT_FOUND"

        # Message belonging to a different conversation -> 404
        wrong_conv_resp = await client.patch(
            f"/api/v1/conversations/{other_conv_id}/messages/{assistant_msg.id}/feedback",
            headers=headers,
            json={"feedback": "up"},
        )
        assert wrong_conv_resp.status_code == 404
        assert wrong_conv_resp.json()["code"] == "NOT_FOUND"

        # Non-existent message UUID -> 404
        missing_resp = await client.patch(
            f"/api/v1/conversations/{conv_id}/messages/{uuid.uuid4()}/feedback",
            headers=headers,
            json={"feedback": "up"},
        )
        assert missing_resp.status_code == 404
        assert missing_resp.json()["code"] == "NOT_FOUND"

    async def test_cross_user_isolation_returns_404(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """User B receives ``404`` for both message listing and feedback on User A's thread."""
        client, session_factory = api_client
        uid_a, headers_a = await _register_and_auth_headers(
            client,
            email="owner@example.com",
            username="Owner",
        )
        _uid_b, headers_b = await _register_and_auth_headers(
            client,
            email="other@example.com",
            username="Other",
        )

        conv_id = await _create_conversation(client, headers_a, title="Private")
        async with session_factory() as session:
            msg = await MessageRepository(session).create_message(
                conv_id,
                role="assistant",
                content="Secret reply",
                user_id=uid_a,
            )
            await session.commit()

        get_b = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers_b,
        )
        assert get_b.status_code == 404
        assert get_b.json()["code"] == "NOT_FOUND"

        patch_b = await client.patch(
            f"/api/v1/conversations/{conv_id}/messages/{msg.id}/feedback",
            headers=headers_b,
            json={"feedback": "down"},
        )
        assert patch_b.status_code == 404
        assert patch_b.json()["code"] == "NOT_FOUND"

        # Missing conversation for owner also returns 404
        missing_conv = await client.get(
            f"/api/v1/conversations/{uuid.uuid4()}/messages",
            headers=headers_a,
        )
        assert missing_conv.status_code == 404
        assert missing_conv.json()["code"] == "NOT_FOUND"
