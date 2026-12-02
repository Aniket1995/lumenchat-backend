"""End-to-end integration tests for ``/api/v1/settings`` against PostgreSQL 16."""

from __future__ import annotations

from collections.abc import AsyncIterator
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import delete, select, text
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
from app.models import Base, UserSettings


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
        JWT_SECRET_KEY="settings-integration-test-secret-32-chars",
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


class TestSettingsAPIIntegration:
    """Full HTTP + PostgreSQL integration tests for ``/api/v1/settings``."""

    async def test_unauthenticated_requests_return_401(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """``GET`` and ``PATCH /api/v1/settings`` reject missing auth with 401."""
        client, _factory = api_client

        get_resp = await client.get("/api/v1/settings")
        assert get_resp.status_code == 401
        assert get_resp.json()["code"] == "UNAUTHORIZED"

        patch_resp = await client.patch("/api/v1/settings", json={"theme_mode": "light"})
        assert patch_resp.status_code == 401
        assert patch_resp.json()["code"] == "UNAUTHORIZED"

    async def test_get_returns_defaults_and_auto_creates_when_missing(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """``GET /settings`` returns defaults and auto-recovers a deleted settings row."""
        client, session_factory = api_client
        user_id, headers = await _register_and_auth_headers(client)

        resp = await client.get("/api/v1/settings", headers=headers)
        assert resp.status_code == 200
        data = resp.json()
        assert data["user_id"] == user_id
        assert data["theme_mode"] == "dark"
        assert data["default_model"] == "gemma4:e2b"
        assert data["system_prompt"] is None
        assert data["temperature"] == 0.7
        assert data["stream_responses"] is True
        assert data["enable_thinking"] is False
        assert "updated_at" in data

        # Remove the row directly to exercise auto-creation resilience
        async with session_factory() as session:
            await session.execute(delete(UserSettings))
            await session.commit()

        recreated_resp = await client.get("/api/v1/settings", headers=headers)
        assert recreated_resp.status_code == 200
        recreated = recreated_resp.json()
        assert recreated["user_id"] == user_id
        assert recreated["theme_mode"] == "dark"
        assert recreated["default_model"] == "gemma4:e2b"

    async def test_patch_persists_partial_updates_boundaries_and_clearing(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """``PATCH /settings`` persists partial edits, boundaries, and prompt clearing."""
        client, session_factory = api_client
        _user_id, headers = await _register_and_auth_headers(client)

        patch_one = await client.patch(
            "/api/v1/settings",
            headers=headers,
            json={
                "theme_mode": "light",
                "system_prompt": "Always respond in concise bullet points.",
                "temperature": 0.0,
                "enable_thinking": True,
            },
        )
        assert patch_one.status_code == 200
        body_one = patch_one.json()
        assert body_one["theme_mode"] == "light"
        assert body_one["system_prompt"] == "Always respond in concise bullet points."
        assert body_one["temperature"] == 0.0
        assert body_one["enable_thinking"] is True
        # Untouched defaults preserved
        assert body_one["default_model"] == "gemma4:e2b"
        assert body_one["stream_responses"] is True

        # Second partial update preserves previous edits and tests upper boundary 2.0
        patch_two = await client.patch(
            "/api/v1/settings",
            headers=headers,
            json={
                "temperature": 2.0,
                "stream_responses": False,
                "default_model": "gemma4:e4b",
            },
        )
        assert patch_two.status_code == 200
        body_two = patch_two.json()
        assert body_two["theme_mode"] == "light"
        assert body_two["system_prompt"] == "Always respond in concise bullet points."
        assert body_two["temperature"] == 2.0
        assert body_two["stream_responses"] is False
        assert body_two["default_model"] == "gemma4:e4b"
        assert body_two["enable_thinking"] is True

        # Clear system_prompt explicitly with null
        patch_clear = await client.patch(
            "/api/v1/settings",
            headers=headers,
            json={"system_prompt": None},
        )
        assert patch_clear.status_code == 200
        assert patch_clear.json()["system_prompt"] is None

        # Verify persistence across subsequent GET and direct PostgreSQL read
        get_after = await client.get("/api/v1/settings", headers=headers)
        assert get_after.status_code == 200
        assert get_after.json()["system_prompt"] is None
        assert get_after.json()["temperature"] == 2.0
        assert get_after.json()["theme_mode"] == "light"

        async with session_factory() as session:
            db_row = await session.scalar(select(UserSettings))
            assert db_row is not None
            assert db_row.theme_mode == "light"
            assert db_row.system_prompt is None
            assert db_row.temperature == 2.0
            assert db_row.stream_responses is False

    @pytest.mark.parametrize(
        "invalid_payload",
        [
            {"temperature": -0.1},
            {"temperature": 2.1},
            {"temperature": None},
            {"system_prompt": "x" * 4001},
            {"theme_mode": "sepia"},
            {"theme_mode": None},
            {"default_model": "   "},
            {"default_model": None},
            {"stream_responses": None},
            {"enable_thinking": None},
        ],
    )
    async def test_patch_invalid_values_return_422_envelope(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
        invalid_payload: dict[str, object],
    ) -> None:
        """Invalid payloads return unified 422 ``VALIDATION_ERROR`` envelope."""
        client, _factory = api_client
        _user_id, headers = await _register_and_auth_headers(client)

        resp = await client.patch("/api/v1/settings", headers=headers, json=invalid_payload)
        assert resp.status_code == 422
        err = resp.json()
        assert err["code"] == "VALIDATION_ERROR"
        assert err["request_id"]

    async def test_settings_are_isolated_per_user(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Updating User A's settings never mutates User B's settings."""
        client, _factory = api_client
        _uid_a, headers_a = await _register_and_auth_headers(
            client,
            email="usera@example.com",
            username="UserA",
        )
        _uid_b, headers_b = await _register_and_auth_headers(
            client,
            email="userb@example.com",
            username="UserB",
        )

        patch_a = await client.patch(
            "/api/v1/settings",
            headers=headers_a,
            json={"theme_mode": "light", "temperature": 1.4},
        )
        assert patch_a.status_code == 200

        get_b = await client.get("/api/v1/settings", headers=headers_b)
        assert get_b.status_code == 200
        assert get_b.json()["theme_mode"] == "dark"
        assert get_b.json()["temperature"] == 0.7

    async def test_patch_system_prompt_4000_boundary_and_toggle_persistence(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession]],
    ) -> None:
        """Exact 4000-char ``system_prompt`` succeeds and boolean toggles persist."""
        client, _factory = api_client
        _uid, headers = await _register_and_auth_headers(client, email="bounds@example.com")
        exact_prompt = "a" * 4000

        resp = await client.patch(
            "/api/v1/settings",
            headers=headers,
            json={
                "system_prompt": exact_prompt,
                "stream_responses": False,
                "enable_thinking": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body["system_prompt"]) == 4000
        assert body["stream_responses"] is False
        assert body["enable_thinking"] is True

        fetched = await client.get("/api/v1/settings", headers=headers)
        assert fetched.status_code == 200
        assert fetched.json()["system_prompt"] == exact_prompt
        assert fetched.json()["stream_responses"] is False
        assert fetched.json()["enable_thinking"] is True
