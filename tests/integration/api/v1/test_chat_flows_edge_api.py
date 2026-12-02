"""Phase B3 edge integration tests for model precedence, auto-title, and SSE edit."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import text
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
from app.models import Base


def _test_db_urls() -> tuple[str, str, str]:
    base_url = get_settings().DATABASE_URL
    parsed = urlparse(base_url)
    test_db_name = f"{parsed.path.lstrip('/')}_test"
    return (
        parsed._replace(path=f"/{test_db_name}").geturl(),
        parsed._replace(scheme="postgresql", path="/postgres").geturl(),
        test_db_name,
    )


async def _ensure_test_database_exists() -> str:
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


def _parse_sse_body(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:].strip()
            elif line.startswith("data: "):
                data_lines.append(line[6:])
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


@pytest_asyncio.fixture
async def pg_engine() -> AsyncIterator[AsyncEngine]:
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
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="b3-chat-edge-integration-secret-32c",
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


async def _register(client: httpx.AsyncClient, *, email: str) -> dict[str, str]:
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": "EdgeUser",
            "password": "StrongPassword123!",
        },
    )
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


class TestChatFlowsEdgeAPI:
    """Phase B3 edge integration tests for precedence, auto-title, and SSE edit."""

    async def test_model_precedence_and_auto_title_rules(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Verifies ``request > conversation > settings`` and 60-char auto-title rules."""
        client, _factory = api_client
        headers = await _register(client, email="precedence@example.com")

        # 1. Update user_settings.default_model -> new default conv inherits it
        await client.patch(
            "/api/v1/settings",
            headers=headers,
            json={"default_model": "mock-settings-model"},
        )
        conv_inherited = (
            await client.post("/api/v1/conversations", headers=headers, json={})
        ).json()
        assert conv_inherited["model"] == "mock-settings-model"

        # Auto-title truncates > 60 chars cleanly with "..." and stays stable on turn 2
        long_prompt = (
            "Explain   the   complete   PostgreSQL   sequence   ordering   "
            "design   for   chat   messages   in   production"
        )
        t1 = await client.post(
            f"/api/v1/conversations/{conv_inherited['id']}/messages",
            headers=headers,
            json={"content": long_prompt},
        )
        assert t1.status_code == 200
        title1 = t1.json()["conversation_title"]
        assert len(title1) <= 60
        assert title1.endswith("...")

        t2 = await client.post(
            f"/api/v1/conversations/{conv_inherited['id']}/messages",
            headers=headers,
            json={"content": "Follow up message"},
        )
        assert t2.status_code == 200
        assert t2.json()["conversation_title"] == title1

        # 2. Custom title & explicit conversation.model are preserved; request.model wins
        conv_custom = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "My Custom Thread", "model": "mock-conv-model"},
            )
        ).json()

        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_custom['id']}/messages/stream",
            headers=headers,
            json={"content": "First prompt in custom thread"},
        ) as sse1:
            assert sse1.status_code == 200
            ev1 = _parse_sse_body((await sse1.aread()).decode("utf-8"))
        assert ev1[0][1]["conversation_title"] == "My Custom Thread"
        assert ev1[0][1]["model"] == "mock-conv-model"

        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_custom['id']}/messages/stream",
            headers=headers,
            json={"content": "Override model", "model": "mock-fast"},
        ) as sse2:
            assert sse2.status_code == 200
            ev2 = _parse_sse_body((await sse2.aread()).decode("utf-8"))
        assert ev2[0][1]["model"] == "mock-fast"

    async def test_sse_edit_and_resend_truncation_and_error_guards(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """SSE edit truncates suffix while keeping prefix; invalid IDs return 404/422."""
        client, session_factory = api_client
        headers = await _register(client, email="sse-edit@example.com")
        conv1 = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Edit Thread"},
            )
        ).json()
        conv2 = (
            await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Other Thread"},
            )
        ).json()
        c1_id = conv1["id"]
        c2_id = conv2["id"]

        turn1 = (
            await client.post(
                f"/api/v1/conversations/{c1_id}/messages",
                headers=headers,
                json={"content": "Keep turn 1"},
            )
        ).json()
        turn2 = (
            await client.post(
                f"/api/v1/conversations/{c1_id}/messages",
                headers=headers,
                json={"content": "Original turn 2"},
            )
        ).json()
        turn3 = (
            await client.post(
                f"/api/v1/conversations/{c1_id}/messages",
                headers=headers,
                json={"content": "Turn 3 to be truncated"},
            )
        ).json()
        other_turn = (
            await client.post(
                f"/api/v1/conversations/{c2_id}/messages",
                headers=headers,
                json={"content": "Other conv message"},
            )
        ).json()
        del turn3

        # SSE edit turn2.user_message -> keeps turn1, replaces turn2 & removes turn3
        async with client.stream(
            "POST",
            f"/api/v1/conversations/{c1_id}/messages/stream",
            headers=headers,
            json={
                "content": "Edited turn 2",
                "edit_message_id": turn2["user_message"]["id"],
            },
        ) as sse_edit:
            assert sse_edit.status_code == 200
            edit_events = _parse_sse_body((await sse_edit.aread()).decode("utf-8"))
        assert edit_events[0][0] == "meta"
        assert edit_events[-1][0] == "done"

        msgs = (
            await client.get(f"/api/v1/conversations/{c1_id}/messages", headers=headers)
        ).json()["items"]
        assert len(msgs) == 4
        assert msgs[0]["id"] == turn1["user_message"]["id"]
        assert msgs[1]["id"] == turn1["assistant_message"]["id"]
        assert msgs[2]["content"] == "Edited turn 2"
        assert msgs[2]["id"] != turn2["user_message"]["id"]

        # 404 when edit_message_id belongs to a different conversation or does not exist
        cross_conv_edit = await client.post(
            f"/api/v1/conversations/{c1_id}/messages/stream",
            headers=headers,
            json={
                "content": "Wrong thread edit",
                "edit_message_id": other_turn["user_message"]["id"],
            },
        )
        assert cross_conv_edit.status_code == 404
        assert cross_conv_edit.json()["code"] == "NOT_FOUND"

        missing_regen = await client.post(
            f"/api/v1/conversations/{c1_id}/messages/{uuid.uuid4()}/regenerate",
            headers=headers,
        )
        assert missing_regen.status_code == 404
        assert missing_regen.json()["code"] == "NOT_FOUND"

        # 422 when regenerating an orphan assistant message with no preceding user message
        orphan_id = uuid.uuid4()
        async with session_factory() as session:
            await session.execute(
                text(
                    "INSERT INTO messages (id, conversation_id, role, content) "
                    "VALUES (:id, :cid, 'assistant', 'Orphan reply')"
                ),
                {"id": orphan_id, "cid": uuid.UUID(c2_id)},
            )
            await session.commit()

        # First delete turn in c2? Actually c2 has user+assistant before orphan, so truncate them:
        async with session_factory() as session:
            await session.execute(
                text(
                    "DELETE FROM messages WHERE conversation_id = :cid AND id != :oid"
                ),
                {"cid": uuid.UUID(c2_id), "oid": orphan_id},
            )
            await session.commit()

        orphan_regen = await client.post(
            f"/api/v1/conversations/{c2_id}/messages/{orphan_id}/regenerate",
            headers=headers,
        )
        assert orphan_regen.status_code == 422
        assert orphan_regen.json()["code"] == "VALIDATION_ERROR"
