"""Integration tests for ``GET /health/live`` and ``GET /health/ready`` probes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings
from app.core.dependencies import get_cache_service, get_llm_provider
from app.db.session import get_db_session
from app.events.cache import CacheService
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


class _HealthyRedisClient:
    """Async Redis stub simulating an operational Redis server."""

    async def ping(self) -> bool:
        return True


class _FailingRedisClient:
    """Async Redis stub simulating an unreachable Redis server."""

    async def ping(self) -> bool:
        raise RedisConnectionError("Simulated Redis outage")


class _BrokenAsyncSession:
    """Session stub simulating an unreachable PostgreSQL database."""

    async def execute(self, _statement: Any) -> None:
        raise ConnectionRefusedError("Simulated PostgreSQL outage")

    async def rollback(self) -> None:
        return None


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
        JWT_SECRET_KEY="health-integration-test-secret-32chars",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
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

    transport = httpx.ASGITransport(app=test_app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            yield client, test_app
    finally:
        test_app.dependency_overrides.clear()


class TestHealthAPIIntegration:
    """Integration tests for ``/health/live`` and ``/health/ready``."""

    async def test_health_live_returns_200(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """``GET /health/live`` returns HTTP 200 and ``{"status": "ok"}``."""
        client, _test_app = api_client
        resp = await client.get("/health/live")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}

    async def test_health_ready_healthy_with_mock_llm_and_redis(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """``GET /health/ready`` returns 200 when Postgres, Redis, and Mock LLM are healthy."""
        client, test_app = api_client
        test_app.dependency_overrides[get_cache_service] = lambda: CacheService(
            redis_client=_HealthyRedisClient()
        )

        resp = await client.get("/health/ready")
        assert resp.status_code == 200
        assert resp.json() == {
            "status": "ready",
            "postgres": True,
            "redis": "ok",
            "llm": "mock",
        }

    async def test_health_ready_with_ollama_reachable_and_unreachable(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """Report ``llm='ok'`` when Ollama responds and ``'unreachable'`` when down."""
        client, test_app = api_client
        test_app.dependency_overrides[get_cache_service] = lambda: CacheService(
            redis_client=_HealthyRedisClient()
        )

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
            ok_resp = await client.get("/health/ready")

        assert ok_resp.status_code == 200
        assert ok_resp.json() == {
            "status": "ready",
            "postgres": True,
            "redis": "ok",
            "llm": "ok",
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
        test_app.dependency_overrides[get_cache_service] = lambda: CacheService(
            redis_client=_FailingRedisClient()
        )
        async with unreachable_http:
            fallback_resp = await client.get("/health/ready")

        assert fallback_resp.status_code == 200
        assert fallback_resp.json() == {
            "status": "ready",
            "postgres": True,
            "redis": "fallback",
            "llm": "unreachable",
        }

    async def test_health_ready_returns_503_on_simulated_postgres_failure(
        self,
        api_client: tuple[httpx.AsyncClient, FastAPI],
    ) -> None:
        """``GET /health/ready`` returns HTTP 503 with ``status='degraded'`` when DB fails."""
        client, test_app = api_client

        async def _broken_db_session() -> AsyncIterator[Any]:
            yield _BrokenAsyncSession()

        test_app.dependency_overrides[get_db_session] = _broken_db_session
        test_app.dependency_overrides[get_cache_service] = lambda: CacheService(
            redis_client=_HealthyRedisClient()
        )

        resp = await client.get("/health/ready")
        assert resp.status_code == 503
        assert resp.json() == {
            "status": "degraded",
            "postgres": False,
            "redis": "ok",
            "llm": "mock",
        }
