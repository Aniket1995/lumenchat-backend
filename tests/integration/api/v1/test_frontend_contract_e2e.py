"""Pre-Frontend E2E contract tests exercising complete FE user journeys against BE."""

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
async def fe_client(pg_engine: AsyncEngine) -> AsyncIterator[httpx.AsyncClient]:
    """Full app client (lifespan + Redis cache + rate limit + MockLLMProvider)."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="fe-contract-e2e-secret-32chars-long",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        CORS_ORIGINS=["http://localhost:5173"],
    )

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

    try:
        async with test_app.router.lifespan_context(test_app):
            transport = httpx.ASGITransport(app=test_app)
            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://testserver",
            ) as client:
                yield client
    finally:
        test_app.dependency_overrides.clear()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


class TestFrontendContractE2E:
    """End-to-end backend readiness checks aligned with ``docs/HLD-FRONTEND.md``."""

    async def test_frontend_e2e_sse_journey_cors_models_stream_feedback_export_logout(
        self,
        fe_client: httpx.AsyncClient,
    ) -> None:
        """Simulates full FE SSE workflow from CORS preflight & auth through export & logout."""
        origin = {"Origin": "http://localhost:5173"}

        # 1. CORS preflight & Register -> /me -> /models -> /settings
        preflight = await fe_client.options(
            "/api/v1/auth/login",
            headers={
                **origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,Content-Type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers["access-control-allow-origin"] == "http://localhost:5173"

        reg = await fe_client.post(
            "/api/v1/auth/register",
            headers=origin,
            json={
                "email": "fe-sse@example.com",
                "username": "FrontendSSE",
                "password": "StrongPassword123!",
            },
        )
        assert reg.status_code == 201
        auth = {"Authorization": f"Bearer {reg.json()['access_token']}", **origin}

        me = await fe_client.get("/api/v1/auth/me", headers=auth)
        assert me.status_code == 200

        models = await fe_client.get("/api/v1/models", headers=auth)
        assert models.status_code == 200
        assert models.json()["provider"] == "mock"
        assert models.json()["default_model"] == "gemma4:e2b"

        settings = await fe_client.get("/api/v1/settings", headers=auth)
        assert settings.status_code == 200
        assert settings.json()["stream_responses"] is True

        # 2. Create conversation -> SSE stream chart & choices -> Feedback
        conv = await fe_client.post("/api/v1/conversations", headers=auth, json={})
        assert conv.status_code == 201
        conv_id = conv.json()["id"]

        async with fe_client.stream(
            "POST",
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=auth,
            json={"content": "Show a latency chart"},
        ) as sse_resp:
            assert sse_resp.status_code == 200
            assert sse_resp.headers["access-control-allow-origin"] == "http://localhost:5173"
            assert sse_resp.headers["x-accel-buffering"] == "no"
            events = _parse_sse_body((await sse_resp.aread()).decode("utf-8"))

        assert events[0][0] == "meta"
        assert events[-1][0] == "done"
        assistant_id = events[-1][1]["message_id"]

        fb = await fe_client.patch(
            f"/api/v1/conversations/{conv_id}/messages/{assistant_id}/feedback",
            headers=auth,
            json={"feedback": "up"},
        )
        assert fb.status_code == 200
        assert fb.json()["feedback"] == "up"

        # 3. Sidebar search & Authenticated Blob Export (.md and .json)
        search = await fe_client.get(
            "/api/v1/conversations",
            headers=auth,
            params={"q": "latency"},
        )
        assert search.status_code == 200
        assert search.json()["total"] == 1

        exp_md = await fe_client.get(
            f"/api/v1/conversations/{conv_id}/export",
            headers=auth,
            params={"format": "md"},
        )
        assert exp_md.status_code == 200
        assert "Chart: Monthly Latency" in exp_md.text
        assert "Content-Disposition" in exp_md.headers.get("access-control-expose-headers", "")

        exp_json = await fe_client.get(
            f"/api/v1/conversations/{conv_id}/export",
            headers=auth,
            params={"format": "json"},
        )
        assert exp_json.status_code == 200
        assert len(exp_json.json()["messages"]) == 2

        # 4. Ordered FE Logout (/logout while token still present -> /me fails 401)
        logout = await fe_client.post("/api/v1/auth/logout", headers=auth)
        assert logout.status_code == 200
        after_logout = await fe_client.get("/api/v1/auth/me", headers=auth)
        assert after_logout.status_code == 401
        assert after_logout.json()["code"] == "UNAUTHORIZED"

    async def test_frontend_e2e_sync_mode_edit_and_regenerate_journey(
        self,
        fe_client: httpx.AsyncClient,
    ) -> None:
        """Simulates FE ``stream_responses=false`` sync send, regenerate, edit, and delete."""
        reg = await fe_client.post(
            "/api/v1/auth/register",
            json={
                "email": "fe-sync@example.com",
                "username": "FrontendSync",
                "password": "StrongPassword123!",
            },
        )
        assert reg.status_code == 201
        auth = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # Switch to non-streaming mode
        patch_settings = await fe_client.patch(
            "/api/v1/settings",
            headers=auth,
            json={"stream_responses": False, "theme_mode": "light"},
        )
        assert patch_settings.status_code == 200
        assert patch_settings.json()["stream_responses"] is False

        conv_id = (
            await fe_client.post("/api/v1/conversations", headers=auth, json={})
        ).json()["id"]

        # Sync send -> returns canonical ChartBlock + ChoicesBlock in rich_blocks
        send1 = await fe_client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=auth,
            json={"content": "Draw a diagram"},
        )
        assert send1.status_code == 200
        s1 = send1.json()
        assert s1["conversation_title"] == "Draw a diagram"
        assert [b["type"] for b in s1["assistant_message"]["rich_blocks"]] == ["image", "choices"]
        u1_id = s1["user_message"]["id"]
        a1_id = s1["assistant_message"]["id"]

        # Sync regenerate
        regen = await fe_client.post(
            f"/api/v1/conversations/{conv_id}/messages/{a1_id}/regenerate",
            headers=auth,
        )
        assert regen.status_code == 200
        assert regen.json()["user_message"]["id"] == u1_id
        assert regen.json()["assistant_message"]["id"] != a1_id

        # Sync edit & resend
        edited = await fe_client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=auth,
            json={"content": "Show a bar chart", "edit_message_id": u1_id},
        )
        assert edited.status_code == 200
        assert edited.json()["user_message"]["id"] != u1_id
        assert [b["type"] for b in edited.json()["assistant_message"]["rich_blocks"]] == [
            "chart",
            "choices",
        ]

        # History ordered strictly by sequence ASC and delete cleans up
        history = await fe_client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=auth,
        )
        assert history.status_code == 200
        items = history.json()["items"]
        assert len(items) == 2
        assert items[0]["sequence"] < items[1]["sequence"]

        deleted = await fe_client.delete(f"/api/v1/conversations/{conv_id}", headers=auth)
        assert deleted.status_code == 204
        assert (
            await fe_client.get(f"/api/v1/conversations/{conv_id}", headers=auth)
        ).status_code == 404
        assert uuid.UUID(conv_id)
