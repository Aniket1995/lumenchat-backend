"""ASGI-level SSE abort integration test verifying PostgreSQL ``is_stopped`` persistence."""

from __future__ import annotations

import asyncio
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
from app.core.dependencies import get_llm_provider
from app.core.security import InMemoryTokenRevocationStore, get_token_revocation_store
from app.db.session import get_db_session
from app.llm.mock_provider import MockLLMProvider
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
async def abort_app_and_client(
    pg_engine: AsyncEngine,
) -> AsyncIterator[tuple[FastAPI, httpx.AsyncClient]]:
    """Yield ``(FastAPI, AsyncClient)`` wired to slow ``MockLLMProvider`` for abort testing."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="chat-abort-integration-secret-32chars",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
    )
    revocation_store = InMemoryTokenRevocationStore()
    slow_provider = MockLLMProvider(slow_chunk_delay=0.02, slow_chunk_count=20)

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
    test_app.dependency_overrides[get_llm_provider] = lambda: slow_provider

    transport = httpx.ASGITransport(app=test_app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield test_app, client
    finally:
        test_app.dependency_overrides.clear()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


async def test_http_sse_client_abort_persists_stopped_message(
    abort_app_and_client: tuple[FastAPI, httpx.AsyncClient],
) -> None:
    """ASGI ``http.disconnect`` mid-SSE persists partial reply with ``is_stopped=True``."""
    test_app, client = abort_app_and_client
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "abort@example.com",
            "username": "AbortUser",
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    conv_resp = await client.post(
        "/api/v1/conversations",
        headers=headers,
        json={"title": "Abort Thread"},
    )
    assert conv_resp.status_code == 201
    conv_id = uuid.UUID(conv_resp.json()["id"])

    body_bytes = json.dumps({"content": "Run slow abort stream"}).encode("utf-8")
    receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await receive_queue.put({"type": "http.request", "body": body_bytes, "more_body": False})

    sent_frames: list[str] = []
    status_code = 0
    disconnect_sent = False

    async def _receive() -> dict[str, Any]:
        return await receive_queue.get()

    async def _send(message: dict[str, Any]) -> None:
        nonlocal status_code, disconnect_sent
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"").decode("utf-8")
            if chunk:
                sent_frames.append(chunk)
            # WHY: Trigger real ASGI disconnect after two token events so Starlette
            # cancels StreamingResponse and exercises shielded abort persistence.
            token_count = sum(1 for frame in sent_frames if "event: token\n" in frame)
            if not disconnect_sent and token_count >= 2:
                disconnect_sent = True
                await receive_queue.put({"type": "http.disconnect"})

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/api/v1/conversations/{conv_id}/messages/stream",
        "raw_path": f"/api/v1/conversations/{conv_id}/messages/stream".encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"authorization", f"Bearer {token}".encode("ascii")),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }

    await test_app(scope, _receive, _send)

    assert status_code == 200
    assert any("event: meta\n" in frame for frame in sent_frames)
    assert not any("event: done\n" in frame for frame in sent_frames)

    msgs_resp = await client.get(
        f"/api/v1/conversations/{conv_id}/messages",
        headers=headers,
    )
    assert msgs_resp.status_code == 200
    items = msgs_resp.json()["items"]
    assert len(items) == 2
    assert items[0]["role"] == "user"
    assert items[1]["role"] == "assistant"
    assert items[1]["is_stopped"] is True
    assert "Chunk 1" in items[1]["content"]


async def _run_raw_asgi_sse_abort(
    test_app: FastAPI,
    *,
    path: str,
    token: str,
    body_dict: dict[str, Any],
    disconnect_on_event: str,
) -> tuple[int, list[str]]:
    """Drive an ASGI SSE request and send ``http.disconnect`` on ``disconnect_on_event``."""
    body_bytes = json.dumps(body_dict).encode("utf-8")
    receive_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    await receive_queue.put({"type": "http.request", "body": body_bytes, "more_body": False})

    sent_frames: list[str] = []
    status_code = 0
    disconnect_sent = False

    async def _receive() -> dict[str, Any]:
        return await receive_queue.get()

    async def _send(message: dict[str, Any]) -> None:
        nonlocal status_code, disconnect_sent
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"").decode("utf-8")
            if chunk:
                sent_frames.append(chunk)
            if not disconnect_sent and any(disconnect_on_event in f for f in sent_frames):
                disconnect_sent = True
                await receive_queue.put({"type": "http.disconnect"})

    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"authorization", f"Bearer {token}".encode("ascii")),
            (b"content-type", b"application/json"),
        ],
        "client": ("127.0.0.1", 50000),
        "server": ("testserver", 80),
    }
    await test_app(scope, _receive, _send)
    return status_code, sent_frames


async def test_http_sse_pre_token_abort_persists_empty_stopped_message(
    abort_app_and_client: tuple[FastAPI, httpx.AsyncClient],
) -> None:
    """Disconnecting right after ``event: meta`` persists ``content=''`` & ``is_stopped=True``."""
    test_app, client = abort_app_and_client
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "empty-abort@example.com",
            "username": "EmptyAbort",
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    conv_id = (
        await client.post(
            "/api/v1/conversations",
            headers=headers,
            json={"title": "Empty Abort"},
        )
    ).json()["id"]

    status_code, sent_frames = await _run_raw_asgi_sse_abort(
        test_app,
        path=f"/api/v1/conversations/{conv_id}/messages/stream",
        token=token,
        body_dict={"content": "Run slow stream before first token"},
        disconnect_on_event="event: meta\n",
    )
    assert status_code == 200
    assert not any("event: token\n" in frame for frame in sent_frames)

    msgs = (
        await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
    ).json()["items"]
    assert len(msgs) == 2
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["is_stopped"] is True
    assert msgs[1]["content"] == ""
    assert msgs[1]["rich_blocks"] is None


async def test_http_sse_regenerate_abort_truncates_and_persists_stopped_message(
    abort_app_and_client: tuple[FastAPI, httpx.AsyncClient],
) -> None:
    """Disconnecting mid-``/regenerate/stream`` replaces old reply with stopped partial."""
    test_app, client = abort_app_and_client
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "regen-abort@example.com",
            "username": "RegenAbort",
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    conv_id = (
        await client.post(
            "/api/v1/conversations",
            headers=headers,
            json={"title": "Regen Abort"},
        )
    ).json()["id"]

    initial = await client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "Slow reply to regenerate"},
    )
    assert initial.status_code == 200
    old_assistant_id = initial.json()["assistant_message"]["id"]

    status_code, sent_frames = await _run_raw_asgi_sse_abort(
        test_app,
        path=f"/api/v1/conversations/{conv_id}/messages/{old_assistant_id}/regenerate/stream",
        token=token,
        body_dict={},
        disconnect_on_event="event: token\n",
    )
    assert status_code == 200
    assert any("event: meta\n" in frame for frame in sent_frames)

    msgs = (
        await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
    ).json()["items"]
    assert len(msgs) == 2
    assert msgs[1]["id"] != old_assistant_id
    assert msgs[1]["is_stopped"] is True
    assert "Chunk 1" in msgs[1]["content"]
