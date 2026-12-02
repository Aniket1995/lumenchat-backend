"""Phase B3 integration tests for Ollama HTTP wire contract, rich tools, and parser E2E."""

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
from app.core.dependencies import get_llm_provider
from app.core.security import InMemoryTokenRevocationStore, get_token_revocation_store
from app.db.session import get_db_session
from app.llm.ollama_provider import OllamaProvider
from app.main import create_app
from app.models import Base
from app.repositories.message_repository import MessageRepository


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
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], FastAPI]]:
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="b3-ollama-wire-integration-secret-32c",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        OLLAMA_NUM_CTX=4096,
        MAX_HISTORY_MESSAGES=16,
        MAX_TOOL_ITERATIONS=3,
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
            yield client, session_factory, test_app
    finally:
        test_app.dependency_overrides.clear()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


async def _register_and_create_conv(
    client: httpx.AsyncClient,
    *,
    email: str,
) -> tuple[uuid.UUID, dict[str, str], uuid.UUID]:
    reg = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": "WireUser",
            "password": "StrongPassword123!",
        },
    )
    assert reg.status_code == 201
    user_id = uuid.UUID(reg.json()["user"]["id"])
    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
    conv = await client.post(
        "/api/v1/conversations",
        headers=headers,
        json={"title": "Wire Test"},
    )
    assert conv.status_code == 201
    return user_id, headers, uuid.UUID(conv.json()["id"])


class TestOllamaWireIntegration:
    """Phase B3.1 integration tests for Ollama HTTP wire protocol and sliding window."""

    async def test_ollama_wire_rtx2060_defaults_thinking_and_sliding_window(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], FastAPI],
    ) -> None:
        """Verifies ``think``, ``num_ctx=4096``, ``temperature``, and 16-msg window."""
        client, session_factory, test_app = api_client
        uid, headers, conv_id = await _register_and_create_conv(
            client,
            email="wire-window@example.com",
        )

        # Seed 18 visible messages so 16-msg window + system_prompt + new user msg is tested
        async with session_factory() as session:
            repo = MessageRepository(session)
            for idx in range(18):
                role = "user" if idx % 2 == 0 else "assistant"
                await repo.create_message(
                    conv_id,
                    role=role,
                    content=f"History turn {idx}",
                    user_id=uid,
                )
            await session.commit()

        captured_payloads: list[dict[str, Any]] = []

        def _ollama_handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            captured_payloads.append(payload)
            lines = []
            if payload.get("think"):
                lines.append(
                    json.dumps({"message": {"thinking": "Deep reasoning"}, "done": False})
                )
            lines.append(json.dumps({"message": {"content": "Wire OK"}, "done": False}))
            lines.append(
                json.dumps(
                    {
                        "model": payload["model"],
                        "done": True,
                        "prompt_eval_count": 22,
                        "eval_count": 4,
                        "done_reason": "stop",
                    }
                )
            )
            return httpx.Response(200, text="\n".join(lines) + "\n")

        mock_http = httpx.AsyncClient(
            base_url="http://ollama.test:11434",
            transport=httpx.MockTransport(_ollama_handler),
        )
        test_app.dependency_overrides[get_llm_provider] = lambda: OllamaProvider(
            client=mock_http,
            default_model="gemma4:e2b",
            num_ctx=4096,
            max_history_messages=16,
        )

        async with mock_http:
            # Configure system_prompt + temperature; enable_thinking stays default False
            await client.patch(
                "/api/v1/settings",
                headers=headers,
                json={"system_prompt": "Always be concise.", "temperature": 0.3},
            )
            sync_resp = await client.post(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=headers,
                json={"content": "Latest question"},
            )
            assert sync_resp.status_code == 200
            assert sync_resp.json()["assistant_message"]["content"] == "Wire OK"
            assert sync_resp.json()["assistant_message"]["thinking"] is None

            first_req = captured_payloads[0]
            assert first_req["think"] is False
            assert first_req["options"] == {"temperature": 0.3, "num_ctx": 4096}
            assert len(first_req["messages"]) == 16
            assert first_req["messages"][0] == {
                "role": "system",
                "content": "Always be concise.",
            }
            assert first_req["messages"][-1] == {
                "role": "user",
                "content": "Latest question",
            }

            # Enable thinking and verify SSE thinking emission + DB persistence
            await client.patch(
                "/api/v1/settings",
                headers=headers,
                json={"enable_thinking": True},
            )
            async with client.stream(
                "POST",
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "Think now"},
            ) as sse_resp:
                assert sse_resp.status_code == 200
                events = _parse_sse_body((await sse_resp.aread()).decode("utf-8"))

            assert captured_payloads[1]["think"] is True
            assert "thinking" in [name for name, _ in events]
            assert events[-1][0] == "done"

    async def test_ollama_wire_multi_round_tool_call_and_error_handling(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], FastAPI],
    ) -> None:
        """Ollama NDJSON tool call round-trips ``role='tool'``; HTTP 500 maps to 502/error."""
        client, _factory, test_app = api_client
        _uid, headers, conv_id = await _register_and_create_conv(
            client,
            email="wire-tools@example.com",
        )
        call_index = 0
        seen_requests: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_index
            call_index += 1
            body = json.loads(request.content.decode("utf-8"))
            seen_requests.append(body)
            if call_index == 1:
                return httpx.Response(
                    200,
                    text=json.dumps(
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "function": {
                                            "name": "render_chart",
                                            "arguments": {
                                                "chart_type": "line",
                                                "title": "Wire Latency",
                                                "x_key": "t",
                                                "series": [{"key": "ms", "label": "ms"}],
                                                "data": [{"t": "1", "ms": 42}],
                                            },
                                        }
                                    }
                                ],
                            },
                            "done": True,
                            "prompt_eval_count": 15,
                            "eval_count": 8,
                        }
                    )
                    + "\n",
                )
            if call_index == 2:
                return httpx.Response(
                    200,
                    text=json.dumps(
                        {
                            "message": {"content": "Chart rendered."},
                            "done": True,
                            "prompt_eval_count": 30,
                            "eval_count": 5,
                        }
                    )
                    + "\n",
                )
            return httpx.Response(500, json={"error": "GPU OOM"})

        mock_http = httpx.AsyncClient(
            base_url="http://ollama.test:11434",
            transport=httpx.MockTransport(_handler),
        )
        test_app.dependency_overrides[get_llm_provider] = lambda: OllamaProvider(
            client=mock_http,
            default_model="gemma4:e2b",
        )

        async with mock_http:
            async with client.stream(
                "POST",
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "Plot latency"},
            ) as sse_resp:
                assert sse_resp.status_code == 200
                events = _parse_sse_body((await sse_resp.aread()).decode("utf-8"))

            names = [n for n, _ in events]
            assert "tool_call" in names
            assert "tool_result" in names
            assert "rich_block" in names
            assert names[-1] == "done"
            assert seen_requests[1]["messages"][-1]["role"] == "tool"

            # Next call hits HTTP 500 -> sync 502 rollback, SSE error event
            sync_fail = await client.post(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=headers,
                json={"content": "Trigger 500"},
            )
            assert sync_fail.status_code == 502
            assert sync_fail.json()["code"] == "LLM_PROVIDER_ERROR"

            async with client.stream(
                "POST",
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "Trigger SSE error"},
            ) as sse_err:
                assert sse_err.status_code == 200
                err_events = _parse_sse_body((await sse_err.aread()).decode("utf-8"))
            assert [n for n, _ in err_events] == ["meta", "error"]
            assert err_events[1][1]["code"] == "LLM_ERROR"
