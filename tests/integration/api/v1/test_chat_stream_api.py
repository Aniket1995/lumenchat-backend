"""Integration tests for sync/SSE chat, edit-and-resend, and regenerate."""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal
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
from app.core.exceptions import LLMProviderError
from app.core.security import InMemoryTokenRevocationStore, get_token_revocation_store
from app.db.session import get_db_session
from app.llm.base import BaseLLMProvider, LLMChunk, LLMMessage, LLMModelInfo
from app.main import create_app
from app.models import Base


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


def _parse_sse_body(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE response text stream into ``(event_name, payload_dict)`` pairs."""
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
) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI]]:
    """Yield an ``httpx.AsyncClient`` and ``FastAPI`` app wired to MockLLMProvider."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="chat-stream-integration-secret-32chars",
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
            yield client, test_app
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
    email: str = "chat-alice@example.com",
    username: str = "Alice",
) -> dict[str, str]:
    """Register a test user and return Authorization headers."""
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": username,
            "password": "StrongPassword123!",
        },
    )
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


async def _create_conversation(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    *,
    title: str | None = None,
) -> str:
    """Create a conversation and return its string UUID."""
    payload: dict[str, Any] = {}
    if title is not None:
        payload["title"] = title
    resp = await client.post("/api/v1/conversations", headers=headers, json=payload)
    assert resp.status_code == 201
    return str(resp.json()["id"])


class TestChatStreamAPIIntegration:
    """End-to-end integration tests for sync and SSE chat + regenerate endpoints."""

    async def test_unauthenticated_and_cross_user_404_isolation(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """All 4 chat endpoints return 401 without JWT and 404 across users."""
        client, _app = api_client
        cid = str(uuid.uuid4())
        mid = str(uuid.uuid4())

        for path, body in (
            (f"/api/v1/conversations/{cid}/messages", {"content": "hi"}),
            (f"/api/v1/conversations/{cid}/messages/stream", {"content": "hi"}),
            (f"/api/v1/conversations/{cid}/messages/{mid}/regenerate", {}),
            (f"/api/v1/conversations/{cid}/messages/{mid}/regenerate/stream", {}),
        ):
            unauth = await client.post(path, json=body)
            assert unauth.status_code == 401
            assert unauth.json()["code"] == "UNAUTHORIZED"

        headers_a = await _register_user(client, email="owner-chat@example.com")
        headers_b = await _register_user(client, email="other-chat@example.com")
        conv_id = await _create_conversation(client, headers_a)

        first = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers_a,
            json={"content": "Secret prompt"},
        )
        assert first.status_code == 200
        assistant_id = first.json()["assistant_message"]["id"]

        for path, body in (
            (f"/api/v1/conversations/{conv_id}/messages", {"content": "hijack"}),
            (f"/api/v1/conversations/{conv_id}/messages/stream", {"content": "hijack"}),
            (f"/api/v1/conversations/{conv_id}/messages/{assistant_id}/regenerate", {}),
            (f"/api/v1/conversations/{conv_id}/messages/{assistant_id}/regenerate/stream", {}),
        ):
            cross = await client.post(path, headers=headers_b, json=body)
            assert cross.status_code == 404
            assert cross.json()["code"] == "NOT_FOUND"

    async def test_sse_stream_headers_thinking_tools_auto_title_and_persistence(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """SSE stream emits ordered events, disables proxy buffering, and persists rich blocks."""
        client, _app = api_client
        headers = await _register_user(client)
        # Enable thinking in user settings so thinking events are emitted
        patch_resp = await client.patch(
            "/api/v1/settings",
            headers=headers,
            json={"enable_thinking": True},
        )
        assert patch_resp.status_code == 200

        conv_id = await _create_conversation(client, headers)  # defaults to "New Chat"

        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "  Show   me   a   chart   please  "},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            assert resp.headers["x-accel-buffering"] == "no"
            assert "no-cache" in resp.headers["cache-control"].lower()
            raw_sse = (await resp.aread()).decode("utf-8")

        events = _parse_sse_body(raw_sse)
        names = [name for name, _ in events]
        assert names[0] == "meta"
        assert "thinking" in names
        assert "tool_call" in names
        assert "tool_result" in names
        assert "rich_block" in names
        assert "token" in names
        assert "choices" in names
        assert names[-1] == "done"

        meta = events[0][1]
        assert meta["conversation_title"] == "Show me a chart please"
        done = events[-1][1]
        assert done["message_id"] == meta["assistant_message_id"]
        assert done["is_stopped"] is False
        assert done["usage"]["cache_status"] == "miss"

        # Verify persisted messages & auto-titled conversation via GET endpoints
        conv_resp = await client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
        assert conv_resp.status_code == 200
        assert conv_resp.json()["title"] == "Show me a chart please"

        msgs_resp = await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
        assert msgs_resp.status_code == 200
        items = msgs_resp.json()["items"]
        assert len(items) == 2
        assert items[0]["role"] == "user"
        assert items[1]["role"] == "assistant"
        assert items[1]["id"] == meta["assistant_message_id"]
        assert items[1]["thinking"]
        assert [b["type"] for b in items[1]["rich_blocks"]] == ["chart", "choices"]

    async def test_sync_send_edit_and_regenerate_flows(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """Covers sync send, edit-and-resend truncation, sync/SSE regenerate, and 422 guards."""
        client, _app = api_client
        headers = await _register_user(client, email="sync-user@example.com")
        conv_id = await _create_conversation(client, headers)

        # Turn 1 (sync, diagram trigger)
        turn1 = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Draw an architecture diagram"},
        )
        assert turn1.status_code == 200
        t1_body = turn1.json()
        assert t1_body["conversation_title"] == "Draw an architecture diagram"
        u1_id = t1_body["user_message"]["id"]
        a1_id = t1_body["assistant_message"]["id"]
        assert [b["type"] for b in t1_body["assistant_message"]["rich_blocks"]] == [
            "image",
            "choices",
        ]

        # Turn 2 (sync, fenced chart trigger)
        turn2 = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Show a fenced chart"},
        )
        assert turn2.status_code == 200
        t2_body = turn2.json()
        assert [b["type"] for b in t2_body["assistant_message"]["rich_blocks"]] == [
            "chart",
            "choices",
        ]

        # Pre-stream 422 when trying to edit an assistant message on /messages/stream
        bad_edit_stream = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "Cannot edit assistant", "edit_message_id": a1_id},
        )
        assert bad_edit_stream.status_code == 422
        assert bad_edit_stream.json()["code"] == "VALIDATION_ERROR"

        # Pre-stream 422 when trying to regenerate a user message on /regenerate/stream
        bad_regen_stream = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/{u1_id}/regenerate/stream",
            headers=headers,
            json={},
        )
        assert bad_regen_stream.status_code == 422
        assert bad_regen_stream.json()["code"] == "VALIDATION_ERROR"

        # Regenerate turn 1 assistant message (omitted body) -> truncates turn 1 assistant + turn 2
        regen_sync = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/{a1_id}/regenerate",
            headers=headers,
        )
        assert regen_sync.status_code == 200
        regen_body = regen_sync.json()
        assert regen_body["user_message"]["id"] == u1_id
        new_a1_id = regen_body["assistant_message"]["id"]
        assert new_a1_id != a1_id

        history_after_regen = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
        )
        assert history_after_regen.status_code == 200
        assert history_after_regen.json()["total"] == 2

        # SSE regenerate on the newly generated assistant message with model override
        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_id}/messages/{new_a1_id}/regenerate/stream",
            headers=headers,
            json={"model": "mock-fast"},
        ) as sse_regen_resp:
            assert sse_regen_resp.status_code == 200
            assert sse_regen_resp.headers["x-accel-buffering"] == "no"
            regen_events = _parse_sse_body((await sse_regen_resp.aread()).decode("utf-8"))

        assert regen_events[0][0] == "meta"
        assert regen_events[0][1]["model"] == "mock-fast"
        assert regen_events[-1][0] == "done"

        # Edit u1 -> truncates u1 + regenerated assistant, inserts new u1 + assistant
        edit_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={
                "content": "Suggest options for next steps",
                "edit_message_id": u1_id,
            },
        )
        assert edit_resp.status_code == 200
        edit_body = edit_resp.json()
        assert edit_body["user_message"]["id"] != u1_id
        assert edit_body["user_message"]["content"] == "Suggest options for next steps"
        assert [b["type"] for b in edit_body["assistant_message"]["rich_blocks"]] == [
            "choices",
        ]

        final_msgs = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
        )
        assert final_msgs.status_code == 200
        final_items = final_msgs.json()["items"]
        assert len(final_items) == 2
        assert final_items[0]["sequence"] < final_items[1]["sequence"]

    async def test_llm_provider_error_sync_502_and_sse_error_event(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """Sync returns 502 with DB rollback while SSE emits ``event: error``."""
        client, test_app = api_client
        headers = await _register_user(client, email="err-user@example.com")
        conv_id = await _create_conversation(client, headers, title="Error Thread")

        class _FailingProvider(BaseLLMProvider):
            @property
            def provider_name(self) -> Literal["ollama", "mock"]:
                return "mock"

            async def list_models(self) -> list[LLMModelInfo]:
                return []

            async def stream_chat(
                self,
                *,
                messages: Sequence[LLMMessage],
                model: str,
                temperature: float = 0.7,
                enable_thinking: bool = False,
                tools: Sequence[dict[str, Any]] | None = None,
                num_ctx: int | None = None,
            ) -> AsyncIterator[LLMChunk]:
                del messages, model, temperature, enable_thinking, tools, num_ctx
                if False:  # pragma: no cover
                    yield LLMChunk(kind="token", delta="")
                raise LLMProviderError("Ollama request timed out after 120s")

        test_app.dependency_overrides[get_llm_provider] = lambda: _FailingProvider()

        # Sync failure -> 502 JSON envelope + transaction rolled back (0 messages saved)
        sync_fail = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Will fail"},
        )
        assert sync_fail.status_code == 502
        assert sync_fail.json()["code"] == "LLM_PROVIDER_ERROR"

        msgs_after_sync_fail = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
        )
        assert msgs_after_sync_fail.json()["total"] == 0

        # SSE failure -> 200 stream ending with event: error (LLM_TIMEOUT)
        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "Will timeout in SSE"},
        ) as sse_fail:
            assert sse_fail.status_code == 200
            events = _parse_sse_body((await sse_fail.aread()).decode("utf-8"))

        assert [name for name, _ in events] == ["meta", "error"]
        assert events[1][1]["code"] == "LLM_TIMEOUT"
