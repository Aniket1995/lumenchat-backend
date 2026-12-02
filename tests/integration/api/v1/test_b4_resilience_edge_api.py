"""Phase B4 edge integration tests for cache invalidation and rate-limit IP/routes."""

from __future__ import annotations

import uuid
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
from app.core.dependencies import get_cache_service, get_llm_provider
from app.core.security import InMemoryTokenRevocationStore, get_token_revocation_store
from app.db.session import get_db_session
from app.events.cache import (
    CacheService,
    conv_messages_cache_key,
    convs_default_cache_key,
)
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
    settings: Settings,
    cache_service: CacheService | None = None,
) -> AsyncIterator[tuple[httpx.AsyncClient, CacheService]]:
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    revocation_store = InMemoryTokenRevocationStore()
    active_cache = cache_service or CacheService.from_settings(settings)

    async def _override_db_session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    test_app: FastAPI = create_app(settings=settings)
    test_app.state.cache_service = active_cache
    test_app.dependency_overrides[get_db_session] = _override_db_session
    test_app.dependency_overrides[get_settings] = lambda: settings
    test_app.dependency_overrides[get_cache_service] = lambda: active_cache
    test_app.dependency_overrides[get_token_revocation_store] = lambda: revocation_store
    test_app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider(
        default_model="gemma4:e2b"
    )

    transport = httpx.ASGITransport(app=test_app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            yield client, active_cache
    finally:
        test_app.dependency_overrides.clear()
        await active_cache.close()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


class TestB4ResilienceEdgeAPI:
    """Phase B4 edge integration tests for cache invalidation and rate limits."""

    async def test_delete_stream_and_edit_invalidate_conv_and_message_caches(
        self,
        pg_engine: AsyncEngine,
    ) -> None:
        """SSE stream, edit-and-resend, and DELETE invalidate conv + msg caches."""
        settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="b4-cache-edge-secret-32chars-long",
            LLM_PROVIDER="mock",
            RATE_LIMIT_ENABLED=False,
        )
        async for client, cache in _build_client(pg_engine, settings=settings):
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": "b4-cache@example.com",
                    "username": "B4Cache",
                    "password": "StrongPassword123!",
                },
            )
            assert reg.status_code == 201
            uid = uuid.UUID(reg.json()["user"]["id"])
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            conv_id = uuid.UUID(
                (
                    await client.post("/api/v1/conversations", headers=headers, json={})
                ).json()["id"]
            )

            try:
                # Populate both caches
                convs_get = await client.get("/api/v1/conversations", headers=headers)
                assert convs_get.status_code == 200
                assert (
                    await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
                ).status_code == 200
                assert await cache.get_json(convs_default_cache_key(uid)) is not None
                assert await cache.get_json(conv_messages_cache_key(uid, conv_id)) is not None

                # SSE stream invalidates both
                async with client.stream(
                    "POST",
                    f"/api/v1/conversations/{conv_id}/messages/stream",
                    headers=headers,
                    json={"content": "First streamed turn"},
                ) as sse_resp:
                    assert sse_resp.status_code == 200
                    await sse_resp.aread()
                assert await cache.get_json(convs_default_cache_key(uid)) is None
                assert await cache.get_json(conv_messages_cache_key(uid, conv_id)) is None

                # Re-populate both caches, then edit_message_id must invalidate both
                convs_get2 = await client.get("/api/v1/conversations", headers=headers)
                assert convs_get2.status_code == 200
                msgs_resp = await client.get(
                    f"/api/v1/conversations/{conv_id}/messages",
                    headers=headers,
                )
                assert msgs_resp.status_code == 200
                user_msg_id = msgs_resp.json()["items"][0]["id"]
                assert await cache.get_json(convs_default_cache_key(uid)) is not None
                assert await cache.get_json(conv_messages_cache_key(uid, conv_id)) is not None

                edit_resp = await client.post(
                    f"/api/v1/conversations/{conv_id}/messages",
                    headers=headers,
                    json={"content": "Edited prompt", "edit_message_id": user_msg_id},
                )
                assert edit_resp.status_code == 200
                assert await cache.get_json(convs_default_cache_key(uid)) is None
                assert await cache.get_json(conv_messages_cache_key(uid, conv_id)) is None

                # Re-populate both caches, then DELETE conversation must invalidate both
                convs_get3 = await client.get("/api/v1/conversations", headers=headers)
                assert convs_get3.status_code == 200
                assert (
                    await client.get(f"/api/v1/conversations/{conv_id}/messages", headers=headers)
                ).status_code == 200
                assert await cache.get_json(convs_default_cache_key(uid)) is not None
                assert await cache.get_json(conv_messages_cache_key(uid, conv_id)) is not None

                del_resp = await client.delete(
                    f"/api/v1/conversations/{conv_id}",
                    headers=headers,
                )
                assert del_resp.status_code == 204
                assert await cache.get_json(convs_default_cache_key(uid)) is None
                assert await cache.get_json(conv_messages_cache_key(uid, conv_id)) is None
            finally:
                await cache.delete(convs_default_cache_key(uid))
                await cache.delete(conv_messages_cache_key(uid, conv_id))

    async def test_shared_auth_ip_bucket_and_x_real_ip_fallback(
        self,
        pg_engine: AsyncEngine,
    ) -> None:
        """All ``/auth/*`` endpoints share IP quota and honor ``X-Real-IP``."""
        settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="b4-auth-ip-edge-secret-32chars-long",
            RATE_LIMIT_ENABLED=True,
            RATE_LIMIT_AUTH_REQUESTS=4,
            RATE_LIMIT_AUTH_WINDOW_SECONDS=60,
        )
        async for client, _cache in _build_client(pg_engine, settings=settings):
            ip_headers = {"X-Real-IP": "198.51.100.77"}

            # 1. register (remaining=3)
            reg = await client.post(
                "/api/v1/auth/register",
                headers=ip_headers,
                json={
                    "email": "realip@example.com",
                    "username": "RealIP",
                    "password": "StrongPassword123!",
                },
            )
            assert reg.status_code == 201
            assert reg.headers["x-ratelimit-remaining"] == "3"
            auth = {"Authorization": f"Bearer {reg.json()['access_token']}", **ip_headers}

            # 2. me (remaining=2)
            me_resp = await client.get("/api/v1/auth/me", headers=auth)
            assert me_resp.status_code == 200
            assert me_resp.headers["x-ratelimit-remaining"] == "2"

            # 3. login (remaining=1)
            login_resp = await client.post(
                "/api/v1/auth/login",
                headers=ip_headers,
                json={"email": "realip@example.com", "password": "StrongPassword123!"},
            )
            assert login_resp.status_code == 200
            assert login_resp.headers["x-ratelimit-remaining"] == "1"

            # 4. logout (remaining=0)
            logout_resp = await client.post("/api/v1/auth/logout", headers=auth)
            assert logout_resp.status_code == 200
            assert logout_resp.headers["x-ratelimit-remaining"] == "0"

            # 5. 5th auth call from same X-Real-IP -> 429
            blocked = await client.post(
                "/api/v1/auth/login",
                headers=ip_headers,
                json={"email": "realip@example.com", "password": "StrongPassword123!"},
            )
            assert blocked.status_code == 429
            assert blocked.json()["code"] == "RATE_LIMIT_EXCEEDED"

    async def test_sync_regenerate_enforces_chat_rate_limit_and_headers(
        self,
        pg_engine: AsyncEngine,
    ) -> None:
        """Sync ``POST .../regenerate`` emits ``X-RateLimit-*`` and triggers 429."""
        settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="b4-regen-rl-edge-secret-32chars-long",
            LLM_PROVIDER="mock",
            RATE_LIMIT_ENABLED=True,
            RATE_LIMIT_CHAT_REQUESTS=2,
            RATE_LIMIT_CHAT_WINDOW_SECONDS=60,
        )
        async for client, _cache in _build_client(pg_engine, settings=settings):
            reg = await client.post(
                "/api/v1/auth/register",
                headers={"X-Forwarded-For": "198.51.100.88"},
                json={
                    "email": "regen-rl@example.com",
                    "username": "RegenRL",
                    "password": "StrongPassword123!",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}
            conv_id = (
                await client.post("/api/v1/conversations", headers=headers, json={})
            ).json()["id"]

            t1 = await client.post(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=headers,
                json={"content": "Seed turn"},
            )
            assert t1.status_code == 200
            assert t1.headers["x-ratelimit-limit"] == "2"
            assert t1.headers["x-ratelimit-remaining"] == "1"
            aid = t1.json()["assistant_message"]["id"]

            r1 = await client.post(
                f"/api/v1/conversations/{conv_id}/messages/{aid}/regenerate",
                headers=headers,
            )
            assert r1.status_code == 200
            assert r1.headers["x-ratelimit-remaining"] == "0"
            new_aid = r1.json()["assistant_message"]["id"]

            r2_blocked = await client.post(
                f"/api/v1/conversations/{conv_id}/messages/{new_aid}/regenerate",
                headers=headers,
            )
            assert r2_blocked.status_code == 429
            assert r2_blocked.json()["code"] == "RATE_LIMIT_EXCEEDED"
