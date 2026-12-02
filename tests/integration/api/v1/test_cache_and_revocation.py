"""Integration tests for two-tier caching, invalidation, IDOR safety, and JWT revocation."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings
from app.core.dependencies import get_cache_service, get_llm_provider
from app.core.security import decode_access_token
from app.db.session import get_db_session
from app.events.cache import (
    CacheService,
    conv_messages_cache_key,
    convs_default_cache_key,
    jwt_blacklist_key,
    settings_cache_key,
)
from app.llm.mock_provider import MockLLMProvider
from app.main import create_app
from app.models import Base, Conversation, Message, UserSettings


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


class _FailingRedisClient:
    """Async Redis stub simulating an unreachable Redis server."""

    async def get(self, key: str) -> str | None:
        raise RedisConnectionError("Simulated Redis outage")

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        raise RedisConnectionError("Simulated Redis outage")

    async def delete(self, *keys: str) -> int:
        raise RedisConnectionError("Simulated Redis outage")

    async def scan_iter(self, match: str = "*", count: int = 100) -> AsyncIterator[str]:
        raise RedisConnectionError("Simulated Redis outage")
        yield match  # pragma: no cover

    async def ping(self) -> bool:
        raise RedisConnectionError("Simulated Redis outage")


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


async def _build_client(
    pg_engine: AsyncEngine,
    *,
    cache_service: CacheService,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], CacheService]]:
    """Build an isolated ``httpx.AsyncClient`` wired to PostgreSQL and ``cache_service``."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="cache-integration-test-secret-32chars",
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
    test_app.state.cache_service = cache_service
    test_app.dependency_overrides[get_db_session] = _override_db_session
    test_app.dependency_overrides[get_settings] = lambda: test_settings
    test_app.dependency_overrides[get_cache_service] = lambda: cache_service
    test_app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider(
        default_model="gemma4:e2b"
    )

    transport = httpx.ASGITransport(app=test_app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            yield client, session_factory, cache_service
    finally:
        test_app.dependency_overrides.clear()
        await cache_service.close()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


@pytest_asyncio.fixture
async def cache_client(
    pg_engine: AsyncEngine,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], CacheService]]:
    """Yield client wired to real Redis (if up, else automatic fallback) + PostgreSQL."""
    cache = CacheService.from_settings(get_settings())
    async for item in _build_client(pg_engine, cache_service=cache):
        yield item


@pytest_asyncio.fixture
async def outage_client(
    pg_engine: AsyncEngine,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], CacheService]]:
    """Yield client wired to a failing Redis stub exercising ``TTLCache`` fallback."""
    cache = CacheService(redis_client=_FailingRedisClient())
    async for item in _build_client(pg_engine, cache_service=cache):
        yield item


async def _register_user(
    client: httpx.AsyncClient,
    *,
    email: str = "alice@example.com",
    username: str = "Alice",
) -> tuple[uuid.UUID, str, dict[str, str]]:
    """Register a user and return ``(user_id, access_token, auth_headers)``."""
    resp = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": username,
            "password": "StrongPassword123!",
        },
    )
    assert resp.status_code == 201
    body = resp.json()
    token = body["access_token"]
    return uuid.UUID(body["user"]["id"]), token, {"Authorization": f"Bearer {token}"}


class TestCacheAndRevocationIntegration:
    """Full HTTP + PostgreSQL + CacheService integration tests."""

    async def test_settings_cache_hit_patch_invalidation_and_fresh_db_read(
        self,
        cache_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], CacheService],
    ) -> None:
        """``GET /settings`` caches ``v1:settings:{user_id}`` and ``PATCH`` invalidates it."""
        client, session_factory, cache = cache_client
        user_id, _token, headers = await _register_user(client)

        try:
            # First GET: miss -> reads DB ("dark") and populates cache
            first = await client.get("/api/v1/settings", headers=headers)
            assert first.status_code == 200
            assert first.json()["theme_mode"] == "dark"
            assert await cache.get_json(settings_cache_key(user_id)) is not None

            # Mutate DB directly behind the cache
            async with session_factory() as session:
                await session.execute(
                    update(UserSettings)
                    .where(UserSettings.user_id == user_id)
                    .values(theme_mode="light")
                )
                await session.commit()

            # Second GET: cache hit still observes stale cached "dark"
            cached_resp = await client.get("/api/v1/settings", headers=headers)
            assert cached_resp.status_code == 200
            assert cached_resp.json()["theme_mode"] == "dark"

            # PATCH invalidates v1:settings:{user_id}
            patch_resp = await client.patch(
                "/api/v1/settings",
                headers=headers,
                json={"temperature": 1.3},
            )
            assert patch_resp.status_code == 200
            assert await cache.get_json(settings_cache_key(user_id)) is None

            # Subsequent GET reads fresh DB row (both DB-mutated theme_mode and patched temp)
            fresh = await client.get("/api/v1/settings", headers=headers)
            assert fresh.status_code == 200
            assert fresh.json()["theme_mode"] == "light"
            assert fresh.json()["temperature"] == 1.3
        finally:
            await cache.delete(settings_cache_key(user_id))

    async def test_conversations_cache_hit_invalidation_and_non_default_bypass(
        self,
        cache_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], CacheService],
    ) -> None:
        """Default ``GET /conversations`` caches ``v1:convs:{user_id}:default`` and invalidates."""
        client, session_factory, cache = cache_client
        user_id, _token, headers = await _register_user(client)

        try:
            created = await client.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Initial Title"},
            )
            assert created.status_code == 201
            conv_id = uuid.UUID(created.json()["id"])

            # Default list GET populates v1:convs:{user_id}:default
            list_one = await client.get("/api/v1/conversations", headers=headers)
            assert list_one.status_code == 200
            assert list_one.json()["items"][0]["title"] == "Initial Title"
            assert await cache.get_json(convs_default_cache_key(user_id)) is not None

            # Mutate title directly in DB behind the cache
            async with session_factory() as session:
                await session.execute(
                    update(Conversation)
                    .where(Conversation.id == conv_id)
                    .values(title="DB Mutated Title")
                )
                await session.commit()

            # Default GET returns cached title
            list_cached = await client.get("/api/v1/conversations", headers=headers)
            assert list_cached.status_code == 200
            assert list_cached.json()["items"][0]["title"] == "Initial Title"

            # Non-default query bypasses default cache and reads fresh DB
            list_filtered = await client.get(
                "/api/v1/conversations",
                headers=headers,
                params={"limit": 10},
            )
            assert list_filtered.status_code == 200
            assert list_filtered.json()["items"][0]["title"] == "DB Mutated Title"

            # PATCH conversation invalidates default list cache -> fresh DB read
            patch_conv = await client.patch(
                f"/api/v1/conversations/{conv_id}",
                headers=headers,
                json={"is_pinned": True},
            )
            assert patch_conv.status_code == 200
            assert await cache.get_json(convs_default_cache_key(user_id)) is None

            list_fresh = await client.get("/api/v1/conversations", headers=headers)
            assert list_fresh.status_code == 200
            assert list_fresh.json()["items"][0]["title"] == "DB Mutated Title"
            assert list_fresh.json()["items"][0]["is_pinned"] is True
        finally:
            await cache.delete(convs_default_cache_key(user_id))

    async def test_messages_cache_idor_isolation_and_write_invalidations(
        self,
        cache_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], CacheService],
    ) -> None:
        """Verifies message cache hit/invalidation, chat telemetry, and cross-user 404 IDOR."""
        client, session_factory, cache = cache_client
        owner_id, _t1, owner_headers = await _register_user(
            client,
            email="owner@example.com",
            username="Owner",
        )
        attacker_id, _t2, attacker_headers = await _register_user(
            client,
            email="attacker@example.com",
            username="Attacker",
        )

        conv_resp = await client.post(
            "/api/v1/conversations",
            headers=owner_headers,
            json={"title": "New Chat"},
        )
        assert conv_resp.status_code == 201
        conv_id = uuid.UUID(conv_resp.json()["id"])

        try:
            # Turn 1: settings not yet cached -> cache_status == "miss"
            turn1 = await client.post(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=owner_headers,
                json={"content": "Hello cache"},
            )
            assert turn1.status_code == 200
            turn1_body = turn1.json()
            assert turn1_body["assistant_message"]["token_usage"]["cache_status"] == "miss"
            assistant_id = uuid.UUID(turn1_body["assistant_message"]["id"])

            # Turn 2: settings now cached -> cache_status == "hit"
            turn2 = await client.post(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=owner_headers,
                json={"content": "Second turn"},
            )
            assert turn2.status_code == 200
            assert turn2.json()["assistant_message"]["token_usage"]["cache_status"] == "hit"

            # Owner GET /messages populates v1:conv:{owner_id}:{conv_id}:msgs
            msgs1 = await client.get(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=owner_headers,
            )
            assert msgs1.status_code == 200
            assert msgs1.json()["total"] == 4
            assert await cache.get_json(conv_messages_cache_key(owner_id, conv_id)) is not None

            # Cross-user IDOR attempt MUST return 404 even with owner cache populated
            idor_resp = await client.get(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=attacker_headers,
            )
            assert idor_resp.status_code == 404
            assert idor_resp.json()["code"] == "NOT_FOUND"
            assert await cache.get_json(conv_messages_cache_key(attacker_id, conv_id)) is None

            # Mutate message content directly in DB -> cached read still shows old content
            async with session_factory() as session:
                await session.execute(
                    update(Message)
                    .where(Message.id == assistant_id)
                    .values(content="Mutated in DB")
                )
                await session.commit()

            msgs_cached = await client.get(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=owner_headers,
            )
            assert msgs_cached.status_code == 200
            assert msgs_cached.json()["items"][1]["content"] != "Mutated in DB"

            # PATCH feedback invalidates message cache -> fresh DB read
            fb_resp = await client.patch(
                f"/api/v1/conversations/{conv_id}/messages/{assistant_id}/feedback",
                headers=owner_headers,
                json={"feedback": "up"},
            )
            assert fb_resp.status_code == 200
            assert await cache.get_json(conv_messages_cache_key(owner_id, conv_id)) is None

            msgs_fresh = await client.get(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=owner_headers,
            )
            assert msgs_fresh.status_code == 200
            assert msgs_fresh.json()["items"][1]["content"] == "Mutated in DB"
            assert msgs_fresh.json()["items"][1]["feedback"] == "up"

            # Regenerate also invalidates message cache and conversation list cache
            regen_resp = await client.post(
                f"/api/v1/conversations/{conv_id}/messages/{assistant_id}/regenerate",
                headers=owner_headers,
                json={},
            )
            assert regen_resp.status_code == 200
            assert await cache.get_json(conv_messages_cache_key(owner_id, conv_id)) is None
            assert await cache.get_json(convs_default_cache_key(owner_id)) is None
        finally:
            await cache.delete(settings_cache_key(owner_id))
            await cache.delete(convs_default_cache_key(owner_id))
            await cache.delete(conv_messages_cache_key(owner_id, conv_id))

    async def test_logout_revokes_jwt_in_blacklist_and_returns_401(
        self,
        cache_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], CacheService],
    ) -> None:
        """``POST /auth/logout`` records ``v1:jwt:blacklist:{jti}`` and blocks ``/me``."""
        client, _factory, cache = cache_client
        _user_id, token, headers = await _register_user(client, email="jwt@example.com")
        payload = decode_access_token(
            token,
            settings=Settings(
                APP_ENV="test",
                JWT_SECRET_KEY="cache-integration-test-secret-32chars",
            ),
        )

        try:
            me_ok = await client.get("/api/v1/auth/me", headers=headers)
            assert me_ok.status_code == 200

            logout_resp = await client.post("/api/v1/auth/logout", headers=headers)
            assert logout_resp.status_code == 200
            assert await cache.is_jti_revoked(payload.jti) is True

            me_revoked = await client.get("/api/v1/auth/me", headers=headers)
            assert me_revoked.status_code == 401
            assert me_revoked.json()["code"] == "UNAUTHORIZED"
        finally:
            await cache.delete(jwt_blacklist_key(payload.jti))

    async def test_redis_outage_falls_back_gracefully_for_cache_and_jwt_revocation(
        self,
        outage_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], CacheService],
    ) -> None:
        """With Redis down, settings/convs cache-aside and JWT logout still succeed via TTLCache."""
        client, _factory, cache = outage_client
        user_id, _token, headers = await _register_user(client, email="outage@example.com")

        assert await cache.is_redis_healthy() is False

        # Settings cache-aside works via TTLCache fallback without 500 errors
        s1 = await client.get("/api/v1/settings", headers=headers)
        assert s1.status_code == 200
        assert await cache.get_json(settings_cache_key(user_id)) is not None

        patch_s = await client.patch(
            "/api/v1/settings",
            headers=headers,
            json={"theme_mode": "light"},
        )
        assert patch_s.status_code == 200
        assert await cache.get_json(settings_cache_key(user_id)) is None

        # Logout revokes token in TTLCache even while Redis raises ConnectionError
        logout_resp = await client.post("/api/v1/auth/logout", headers=headers)
        assert logout_resp.status_code == 200

        me_after_logout: Any = await client.get("/api/v1/auth/me", headers=headers)
        assert me_after_logout.status_code == 401
        assert me_after_logout.json()["code"] == "UNAUTHORIZED"
