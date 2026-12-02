"""Integration tests for ``GET /api/v1/models`` with Mock and mocked Ollama providers."""

from __future__ import annotations

from collections.abc import AsyncIterator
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
) -> AsyncIterator[tuple[httpx.AsyncClient, FastAPI]]:
    """Yield an ``httpx.AsyncClient`` and ``FastAPI`` app wired to PostgreSQL test DB."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="models-integration-test-secret-32chars",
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


async def _register_and_auth_headers(client: httpx.AsyncClient) -> dict[str, str]:
    """Register a test user and return ``Authorization`` headers."""
    response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": "models-user@example.com",
            "username": "ModelsUser",
            "password": "StrongPassword123!",
        },
    )
    assert response.status_code == 201
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


class TestModelsAPIIntegration:
    """Integration tests for ``GET /api/v1/models``."""

    async def test_unauthenticated_models_request_returns_401(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """Rejects unauthenticated requests with standardized 401 envelope."""
        client, _app = api_client
        resp = await client.get("/api/v1/models")
        assert resp.status_code == 401
        assert resp.json()["code"] == "UNAUTHORIZED"

    async def test_get_models_with_mock_provider(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """Returns 200 with ``provider='mock'`` and deterministic available models."""
        client, _app = api_client
        headers = await _register_and_auth_headers(client)

        resp = await client.get("/api/v1/models", headers=headers)
        assert resp.status_code == 200
        body = resp.json()
        assert body == {
            "provider": "mock",
            "default_model": "gemma4:e2b",
            "models": [
                {"name": "gemma4:e2b", "size_bytes": 0, "available": True},
                {"name": "mock-fast", "size_bytes": 0, "available": True},
            ],
        }

    async def test_get_models_with_mocked_ollama_provider_reachable_and_unreachable(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """Returns ``provider='ollama'`` for both reachable ``/api/tags`` and fallback."""
        client, test_app = api_client
        headers = await _register_and_auth_headers(client)

        def _reachable_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={"models": [{"name": "gemma4:e2b", "size": 4600000000}]},
            )

        reachable_http = httpx.AsyncClient(
            base_url="http://ollama.test:11434",
            transport=httpx.MockTransport(_reachable_handler),
        )
        test_app.dependency_overrides[get_llm_provider] = lambda: OllamaProvider(
            client=reachable_http,
            default_model="gemma4:e2b",
        )
        async with reachable_http:
            ok_resp = await client.get("/api/v1/models", headers=headers)

        assert ok_resp.status_code == 200
        assert ok_resp.json() == {
            "provider": "ollama",
            "default_model": "gemma4:e2b",
            "models": [
                {"name": "gemma4:e2b", "size_bytes": 4600000000, "available": True},
            ],
        }

        def _unreachable_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=request)

        unreachable_http = httpx.AsyncClient(
            base_url="http://ollama.test:11434",
            transport=httpx.MockTransport(_unreachable_handler),
        )
        test_app.dependency_overrides[get_llm_provider] = lambda: OllamaProvider(
            client=unreachable_http,
            default_model="gemma4:e2b",
        )
        async with unreachable_http:
            fallback_resp = await client.get("/api/v1/models", headers=headers)

        assert fallback_resp.status_code == 200
        assert fallback_resp.json() == {
            "provider": "ollama",
            "default_model": "gemma4:e2b",
            "models": [
                {"name": "gemma4:e2b", "size_bytes": None, "available": False},
            ],
        }
