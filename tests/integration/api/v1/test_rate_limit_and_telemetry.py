"""Integration tests for sliding-window rate limiting and ``token_usage`` telemetry."""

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
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings
from app.core.dependencies import get_llm_provider, get_rate_limiter
from app.core.rate_limiter import SlidingWindowRateLimiter
from app.core.security import InMemoryTokenRevocationStore, get_token_revocation_store
from app.db.session import get_db_session
from app.llm.mock_provider import MockLLMProvider
from app.main import create_app
from app.models import Base, Message

ClientBundle = tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], FastAPI]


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


class _FailingRateLimitRedis:
    """Async Redis stub simulating an unreachable Redis node for rate limiting."""

    def pipeline(self, *, transaction: bool = True) -> Any:
        del transaction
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
    settings: Settings,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> AsyncIterator[
    tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], FastAPI]
]:
    """Build an isolated ``httpx.AsyncClient`` wired to PostgreSQL and ``settings``."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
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

    test_app: FastAPI = create_app(settings=settings)
    test_app.dependency_overrides[get_db_session] = _override_db_session
    test_app.dependency_overrides[get_settings] = lambda: settings
    test_app.dependency_overrides[get_token_revocation_store] = lambda: revocation_store
    test_app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider(
        default_model="gemma4:e2b"
    )
    if rate_limiter is not None:
        test_app.state.rate_limiter = rate_limiter
        test_app.dependency_overrides[get_rate_limiter] = lambda: rate_limiter

    transport = httpx.ASGITransport(app=test_app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            yield client, session_factory, test_app
    finally:
        active_limiter = getattr(test_app.state, "rate_limiter", None)
        if isinstance(active_limiter, SlidingWindowRateLimiter):
            await active_limiter.close()
        test_app.dependency_overrides.clear()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


@pytest_asyncio.fixture
async def tight_limit_client(
    pg_engine: AsyncEngine,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], FastAPI]]:
    """Client with tight rate limits (auth=3/60s, chat=3/60s) backed by Redis."""
    settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="rate-limit-integration-secret-32chars",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_AUTH_REQUESTS=3,
        RATE_LIMIT_AUTH_WINDOW_SECONDS=60,
        RATE_LIMIT_CHAT_REQUESTS=3,
        RATE_LIMIT_CHAT_WINDOW_SECONDS=60,
    )
    async for bundle in _build_client(pg_engine, settings=settings):
        yield bundle


@pytest_asyncio.fixture
async def disabled_limit_client(
    pg_engine: AsyncEngine,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], FastAPI]]:
    """Client with ``RATE_LIMIT_ENABLED=False`` and small nominal limits."""
    settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="rate-limit-disabled-secret-32chars",
        LLM_PROVIDER="mock",
        RATE_LIMIT_ENABLED=False,
        RATE_LIMIT_AUTH_REQUESTS=1,
        RATE_LIMIT_CHAT_REQUESTS=1,
    )
    async for bundle in _build_client(pg_engine, settings=settings):
        yield bundle


@pytest_asyncio.fixture
async def outage_limit_client(
    pg_engine: AsyncEngine,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], FastAPI]]:
    """Client whose ``SlidingWindowRateLimiter`` encounters Redis ConnectionError."""
    settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="rate-limit-outage-secret-32chars",
        LLM_PROVIDER="mock",
        RATE_LIMIT_ENABLED=True,
        RATE_LIMIT_AUTH_REQUESTS=2,
        RATE_LIMIT_CHAT_REQUESTS=2,
    )
    limiter = SlidingWindowRateLimiter(
        redis_client=_FailingRateLimitRedis(),
        enabled=True,
    )
    async for bundle in _build_client(pg_engine, settings=settings, rate_limiter=limiter):
        yield bundle


async def _register_user(
    client: httpx.AsyncClient,
    *,
    email: str,
    ip: str = "198.51.100.1",
) -> dict[str, str]:
    """Register a user with an isolated ``X-Forwarded-For`` IP and return auth headers."""
    resp = await client.post(
        "/api/v1/auth/register",
        headers={"X-Forwarded-For": ip},
        json={
            "email": email,
            "username": email.split("@")[0],
            "password": "StrongPassword123!",
        },
    )
    assert resp.status_code == 201
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


async def _create_conversation(client: httpx.AsyncClient, headers: dict[str, str]) -> str:
    """Create a conversation and return its string UUID."""
    resp = await client.post("/api/v1/conversations", headers=headers, json={})
    assert resp.status_code == 201
    return str(resp.json()["id"])


def _assert_rate_headers(headers: httpx.Headers, *, limit: int, remaining: int) -> None:
    """Assert presence and exact values of ``X-RateLimit-*`` HTTP headers."""
    assert headers["x-ratelimit-limit"] == str(limit)
    assert headers["x-ratelimit-remaining"] == str(remaining)
    assert int(headers["x-ratelimit-reset"]) > 0


class TestRateLimitAndTelemetryIntegration:
    """End-to-end integration tests for rate-limit headers, 429s, and token telemetry."""

    async def test_auth_login_rate_limit_headers_ip_isolation_and_429_envelope(
        self,
        tight_limit_client: ClientBundle,
    ) -> None:
        """``/auth/login`` emits ``X-RateLimit-*``, isolates IPs, and returns 429 envelope."""
        client, _factory, _app = tight_limit_client
        # Register using a separate setup IP so login IP starts with full quota=3.
        await _register_user(client, email="ratelimit-auth@example.com", ip="203.0.113.250")

        login_ip = "203.0.113.10, 10.0.0.1"
        for expected_remaining in (2, 1, 0):
            resp = await client.post(
                "/api/v1/auth/login",
                headers={"X-Forwarded-For": login_ip},
                json={"email": "ratelimit-auth@example.com", "password": "StrongPassword123!"},
            )
            assert resp.status_code == 200
            _assert_rate_headers(resp.headers, limit=3, remaining=expected_remaining)

        blocked = await client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": login_ip},
            json={"email": "ratelimit-auth@example.com", "password": "StrongPassword123!"},
        )
        assert blocked.status_code == 429
        _assert_rate_headers(blocked.headers, limit=3, remaining=0)
        assert int(blocked.headers["retry-after"]) >= 1
        err = blocked.json()
        assert err["code"] == "RATE_LIMIT_EXCEEDED"
        assert err["request_id"]
        assert "Rate limit exceeded" in err["detail"]

        # A distinct client IP still has its own fresh quota
        other_ip_resp = await client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "203.0.113.99"},
            json={"email": "ratelimit-auth@example.com", "password": "StrongPassword123!"},
        )
        assert other_ip_resp.status_code == 200
        _assert_rate_headers(other_ip_resp.headers, limit=3, remaining=2)

    async def test_chat_sync_and_sse_stream_headers_user_isolation_and_429(
        self,
        tight_limit_client: ClientBundle,
    ) -> None:
        """Both JSON and ``StreamingResponse`` chat routes enforce user-scoped limits."""
        client, _factory, _app = tight_limit_client
        headers_a = await _register_user(client, email="chat-a@example.com", ip="198.51.100.11")
        headers_b = await _register_user(client, email="chat-b@example.com", ip="198.51.100.12")
        conv_a = await _create_conversation(client, headers_a)
        conv_b = await _create_conversation(client, headers_b)

        # 1. Sync send -> remaining=2
        sync_resp = await client.post(
            f"/api/v1/conversations/{conv_a}/messages",
            headers=headers_a,
            json={"content": "First sync prompt"},
        )
        assert sync_resp.status_code == 200
        _assert_rate_headers(sync_resp.headers, limit=3, remaining=2)
        assistant_id = sync_resp.json()["assistant_message"]["id"]

        # 2. SSE stream send -> StreamingResponse includes X-RateLimit-* headers, remaining=1
        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_a}/messages/stream",
            headers=headers_a,
            json={"content": "Second SSE prompt"},
        ) as sse_resp:
            assert sse_resp.status_code == 200
            _assert_rate_headers(sse_resp.headers, limit=3, remaining=1)
            assert sse_resp.headers["x-accel-buffering"] == "no"
            await sse_resp.aread()

        # 3. SSE regenerate -> StreamingResponse includes X-RateLimit-* headers, remaining=0
        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_a}/messages/{assistant_id}/regenerate/stream",
            headers=headers_a,
            json={},
        ) as regen_sse_resp:
            assert regen_sse_resp.status_code == 200
            _assert_rate_headers(regen_sse_resp.headers, limit=3, remaining=0)
            await regen_sse_resp.aread()

        # 4. 4th chat call for user A -> 429 RATE_LIMIT_EXCEEDED
        blocked_chat = await client.post(
            f"/api/v1/conversations/{conv_a}/messages",
            headers=headers_a,
            json={"content": "Should be throttled"},
        )
        assert blocked_chat.status_code == 429
        _assert_rate_headers(blocked_chat.headers, limit=3, remaining=0)
        assert int(blocked_chat.headers["retry-after"]) >= 1
        assert blocked_chat.json()["code"] == "RATE_LIMIT_EXCEEDED"
        assert blocked_chat.json()["request_id"]

        # User B is unaffected by user A's exhaustion
        user_b_resp = await client.post(
            f"/api/v1/conversations/{conv_b}/messages",
            headers=headers_b,
            json={"content": "User B is not throttled"},
        )
        assert user_b_resp.status_code == 200
        _assert_rate_headers(user_b_resp.headers, limit=3, remaining=2)

    async def test_rate_limit_enabled_false_bypass_and_redis_outage_fallback(
        self,
        disabled_limit_client: ClientBundle,
        outage_limit_client: ClientBundle,
    ) -> None:
        """``RATE_LIMIT_ENABLED=False`` bypasses limiting; Redis outage fails open to memory."""
        disabled_client, _f1, _a1 = disabled_limit_client
        headers_dis = await _register_user(
            disabled_client,
            email="disabled@example.com",
            ip="198.51.100.20",
        )
        # Nominal auth limit=1, yet repeated logins succeed when RATE_LIMIT_ENABLED=False
        for _ in range(4):
            resp = await disabled_client.post(
                "/api/v1/auth/login",
                headers={"X-Forwarded-For": "198.51.100.20"},
                json={"email": "disabled@example.com", "password": "StrongPassword123!"},
            )
            assert resp.status_code == 200
            assert "x-ratelimit-limit" not in resp.headers

        # Nominal chat limit=1, yet repeated chat calls succeed when RATE_LIMIT_ENABLED=False
        conv_dis = await _create_conversation(disabled_client, headers_dis)
        for idx in range(3):
            chat_resp = await disabled_client.post(
                f"/api/v1/conversations/{conv_dis}/messages",
                headers=headers_dis,
                json={"content": f"Bypass check {idx}"},
            )
            assert chat_resp.status_code == 200
            assert "x-ratelimit-limit" not in chat_resp.headers

        outage_client, _f2, _a2 = outage_limit_client
        await _register_user(outage_client, email="outage-rl@example.com", ip="198.51.100.30")
        for expected_rem in (1, 0):
            ok = await outage_client.post(
                "/api/v1/auth/login",
                headers={"X-Forwarded-For": "198.51.100.31"},
                json={"email": "outage-rl@example.com", "password": "StrongPassword123!"},
            )
            assert ok.status_code == 200
            _assert_rate_headers(ok.headers, limit=2, remaining=expected_rem)

        throttled = await outage_client.post(
            "/api/v1/auth/login",
            headers={"X-Forwarded-For": "198.51.100.31"},
            json={"email": "outage-rl@example.com", "password": "StrongPassword123!"},
        )
        assert throttled.status_code == 429
        assert throttled.json()["code"] == "RATE_LIMIT_EXCEEDED"

    async def test_sse_and_sync_token_usage_telemetry_and_db_persistence(
        self,
        pg_engine: AsyncEngine,
    ) -> None:
        """Verifies ``done.usage`` and DB ``Message.token_usage`` across miss -> hit turns."""
        settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="telemetry-integration-secret-32chars",
            LLM_PROVIDER="mock",
            OLLAMA_DEFAULT_MODEL="gemma4:e2b",
            RATE_LIMIT_ENABLED=True,
        )
        async for client, session_factory, _app in _build_client(pg_engine, settings=settings):
            headers = await _register_user(
                client,
                email="telemetry@example.com",
                ip="198.51.100.50",
            )
            conv_id = await _create_conversation(client, headers)

            # SSE Turn 1: settings cache miss -> done.usage.cache_status == "miss"
            async with client.stream(
                "POST",
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "Explain telemetry turn one"},
            ) as sse1:
                assert sse1.status_code == 200
                _assert_rate_headers(sse1.headers, limit=30, remaining=29)
                events1 = _parse_sse_body((await sse1.aread()).decode("utf-8"))

            done1 = events1[-1][1]
            assert events1[-1][0] == "done"
            usage1 = done1["usage"]
            assert usage1["prompt_tokens"] > 0
            assert usage1["eval_tokens"] > 0
            assert usage1["ttft_ms"] >= 0
            assert usage1["tokens_per_sec"] > 0
            assert usage1["cache_status"] == "miss"

            # Verify identical token_usage persisted on Message row in PostgreSQL
            async with session_factory() as session:
                db_msg1 = await session.scalar(
                    select(Message).where(Message.id == uuid.UUID(done1["message_id"]))
                )
                assert db_msg1 is not None
                assert db_msg1.token_usage == usage1

            # SSE Turn 2: settings now cached -> done.usage.cache_status == "hit"
            async with client.stream(
                "POST",
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "Explain telemetry turn two"},
            ) as sse2:
                assert sse2.status_code == 200
                _assert_rate_headers(sse2.headers, limit=30, remaining=28)
                events2 = _parse_sse_body((await sse2.aread()).decode("utf-8"))

            done2 = events2[-1][1]
            usage2 = done2["usage"]
            assert usage2["prompt_tokens"] > 0
            assert usage2["eval_tokens"] > 0
            assert usage2["ttft_ms"] >= 0
            assert usage2["tokens_per_sec"] > 0
            assert usage2["cache_status"] == "hit"

            # Sync Turn 3: still cache hit, returned in ChatTurnResponse and persisted
            sync_resp = await client.post(
                f"/api/v1/conversations/{conv_id}/messages",
                headers=headers,
                json={"content": "Sync telemetry turn three"},
            )
            assert sync_resp.status_code == 200
            _assert_rate_headers(sync_resp.headers, limit=30, remaining=27)
            sync_usage = sync_resp.json()["assistant_message"]["token_usage"]
            assert sync_usage["prompt_tokens"] > 0
            assert sync_usage["eval_tokens"] > 0
            assert sync_usage["ttft_ms"] >= 0
            assert sync_usage["tokens_per_sec"] > 0
            assert sync_usage["cache_status"] == "hit"
