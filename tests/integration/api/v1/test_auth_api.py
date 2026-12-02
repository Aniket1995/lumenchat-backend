"""End-to-end integration tests for ``/api/v1/auth/*`` against PostgreSQL 16."""

from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import timedelta
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings
from app.core.security import (
    InMemoryTokenRevocationStore,
    create_access_token,
    get_token_revocation_store,
)
from app.db.session import get_db_session
from app.main import create_app
from app.models import Base, User, UserSettings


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
async def auth_client(
    pg_engine: AsyncEngine,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Settings]]:
    """Yield an ``httpx.AsyncClient`` wired to PostgreSQL test session & fresh store."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="integration-test-secret-key-32-chars",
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
            yield client, session_factory, test_settings
    finally:
        test_app.dependency_overrides.clear()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


class TestAuthAPIIntegration:
    """Full HTTP + PostgreSQL integration tests for ``/api/v1/auth/*``."""

    async def test_register_creates_user_and_default_settings(
        self,
        auth_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Settings],
    ) -> None:
        """``POST /register`` returns 201, Bearer token, and persists ``user_settings``."""
        client, session_factory, _settings = auth_client

        response = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "  Alice@Example.com ",
                "username": "  Alice  ",
                "password": "StrongPassword123!",
            },
        )
        assert response.status_code == 201
        body = response.json()
        assert body["token_type"] == "bearer"
        assert isinstance(body["access_token"], str) and body["access_token"]
        assert body["user"]["email"] == "alice@example.com"
        assert body["user"]["username"] == "Alice"
        assert "id" in body["user"]
        assert "created_at" in body["user"]

        async with session_factory() as session:
            db_user = await session.scalar(
                select(User).where(User.email == "alice@example.com")
            )
            assert db_user is not None
            assert db_user.hashed_password.startswith("$argon2id$")

            db_settings = await session.scalar(
                select(UserSettings).where(UserSettings.user_id == db_user.id)
            )
            assert db_settings is not None
            assert db_settings.theme_mode == "dark"
            assert db_settings.default_model == "gemma4:e2b"
            assert db_settings.temperature == 0.7

    async def test_register_duplicate_email_returns_409_envelope(
        self,
        auth_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Settings],
    ) -> None:
        """Duplicate registration (case-insensitive) returns 409 error envelope."""
        client, _factory, _settings = auth_client
        payload = {
            "email": "dup@example.com",
            "username": "FirstUser",
            "password": "StrongPassword123!",
        }
        first = await client.post("/api/v1/auth/register", json=payload)
        assert first.status_code == 201

        second = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "DUP@example.com",
                "username": "SecondUser",
                "password": "AnotherPassword123!",
            },
        )
        assert second.status_code == 409
        err = second.json()
        assert err["code"] == "CONFLICT"
        assert "already registered" in err["detail"]
        assert err["request_id"]

    async def test_register_invalid_payload_returns_422_envelope(
        self,
        auth_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Settings],
    ) -> None:
        """Short password or invalid email triggers unified 422 JSON error envelope."""
        client, _factory, _settings = auth_client

        short_pw = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "valid@example.com",
                "username": "ValidUser",
                "password": "short",
            },
        )
        assert short_pw.status_code == 422
        assert short_pw.json()["code"] == "VALIDATION_ERROR"
        assert short_pw.json()["request_id"]

        bad_email = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "not-an-email",
                "username": "ValidUser",
                "password": "StrongPassword123!",
            },
        )
        assert bad_email.status_code == 422
        assert bad_email.json()["code"] == "VALIDATION_ERROR"

    async def test_login_success_wrong_password_401_and_inactive_403(
        self,
        auth_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Settings],
    ) -> None:
        """``POST /login`` handles success (200), bad password (401), and inactive (403)."""
        client, session_factory, _settings = auth_client

        await client.post(
            "/api/v1/auth/register",
            json={
                "email": "bob@example.com",
                "username": "Bob",
                "password": "BobPassword123!",
            },
        )

        ok_resp = await client.post(
            "/api/v1/auth/login",
            json={"email": "  BOB@example.com ", "password": "BobPassword123!"},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json()["token_type"] == "bearer"
        assert ok_resp.json()["user"]["email"] == "bob@example.com"

        bad_pw_resp = await client.post(
            "/api/v1/auth/login",
            json={"email": "bob@example.com", "password": "WrongPassword!"},
        )
        assert bad_pw_resp.status_code == 401
        assert bad_pw_resp.json()["code"] == "UNAUTHORIZED"

        # Deactivate user directly in DB and verify 403 Forbidden on login
        async with session_factory() as session:
            db_user = await session.scalar(select(User).where(User.email == "bob@example.com"))
            assert db_user is not None
            db_user.is_active = False
            await session.commit()

        inactive_resp = await client.post(
            "/api/v1/auth/login",
            json={"email": "bob@example.com", "password": "BobPassword123!"},
        )
        assert inactive_resp.status_code == 403
        assert inactive_resp.json()["code"] == "FORBIDDEN"

    async def test_me_requires_valid_token_and_logout_revokes_jti(
        self,
        auth_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Settings],
    ) -> None:
        """``GET /me`` returns 401 on missing/bad/revoked tokens and 200 when valid."""
        client, _factory, test_settings = auth_client

        # Missing token -> 401
        missing_resp = await client.get("/api/v1/auth/me")
        assert missing_resp.status_code == 401
        assert missing_resp.json()["code"] == "UNAUTHORIZED"

        # Invalid token -> 401
        bad_resp = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer invalid.jwt.token"},
        )
        assert bad_resp.status_code == 401
        assert bad_resp.json()["code"] == "UNAUTHORIZED"

        # Register and verify /me succeeds with issued token
        reg_resp = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "carol@example.com",
                "username": "Carol",
                "password": "CarolPassword123!",
            },
        )
        assert reg_resp.status_code == 201
        token = reg_resp.json()["access_token"]
        user_id = reg_resp.json()["user"]["id"]
        auth_headers = {"Authorization": f"Bearer {token}"}

        me_resp = await client.get("/api/v1/auth/me", headers=auth_headers)
        assert me_resp.status_code == 200
        assert me_resp.json()["id"] == user_id
        assert me_resp.json()["email"] == "carol@example.com"

        # Expired token -> 401
        expired_token, _jti, _exp = create_access_token(
            user_id,
            settings=test_settings,
            expires_delta=timedelta(seconds=-5),
        )
        expired_resp = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        assert expired_resp.status_code == 401

        # Logout revokes jti -> subsequent /me with same token returns 401
        logout_resp = await client.post("/api/v1/auth/logout", headers=auth_headers)
        assert logout_resp.status_code == 200
        assert logout_resp.json() == {"detail": "Logged out"}

        revoked_me_resp = await client.get("/api/v1/auth/me", headers=auth_headers)
        assert revoked_me_resp.status_code == 401
        assert revoked_me_resp.json()["code"] == "UNAUTHORIZED"

    async def test_me_rejects_deactivated_user_with_401(
        self,
        auth_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Settings],
    ) -> None:
        """``GET /me`` returns 401 if a user is deactivated after token issuance."""
        client, session_factory, _settings = auth_client
        reg_resp = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "deact@example.com",
                "username": "Deact",
                "password": "DeactPassword123!",
            },
        )
        assert reg_resp.status_code == 201
        token = reg_resp.json()["access_token"]

        async with session_factory() as session:
            db_user = await session.scalar(
                select(User).where(User.email == "deact@example.com")
            )
            assert db_user is not None
            db_user.is_active = False
            await session.commit()

        me_resp = await client.get(
            "/api/v1/auth/me",
            headers={"Authorization": f"Bearer {token}"},
        )
        assert me_resp.status_code == 401
        assert me_resp.json()["code"] == "UNAUTHORIZED"

    async def test_tampered_jwt_and_malformed_auth_headers_return_401(
        self,
        auth_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Settings],
    ) -> None:
        """Wrong-secret JWTs and non-Bearer schemes return unified 401 envelopes."""
        client, _factory, _settings = auth_client
        reg_resp = await client.post(
            "/api/v1/auth/register",
            json={
                "email": "tamper@example.com",
                "username": "Tamper",
                "password": "StrongPassword123!",
            },
        )
        assert reg_resp.status_code == 201
        user_id = reg_resp.json()["user"]["id"]

        wrong_secret_settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="completely-different-signing-secret-32chars",
        )
        forged_token, _jti, _exp = create_access_token(user_id, settings=wrong_secret_settings)

        for auth_header in (
            f"Bearer {forged_token}",
            "Basic dXNlcjpwYXNz",
            "Bearer ",
        ):
            resp = await client.get("/api/v1/auth/me", headers={"Authorization": auth_header})
            assert resp.status_code == 401
            assert resp.json()["code"] == "UNAUTHORIZED"
            assert resp.json()["request_id"]

    async def test_default_cache_service_logout_and_double_logout_returns_401(
        self,
        pg_engine: AsyncEngine,
    ) -> None:
        """Without ``get_token_revocation_store`` override, logout uses ``CacheService``."""
        session_factory = async_sessionmaker(
            pg_engine,
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
        test_settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="default-cache-auth-secret-32chars",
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

        try:
            async with test_app.router.lifespan_context(test_app):
                transport = httpx.ASGITransport(app=test_app)
                async with httpx.AsyncClient(
                    transport=transport,
                    base_url="http://testserver",
                ) as client:
                    reg = await client.post(
                        "/api/v1/auth/register",
                        json={
                            "email": "cache-logout@example.com",
                            "username": "CacheLogout",
                            "password": "StrongPassword123!",
                        },
                    )
                    assert reg.status_code == 201
                    headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

                    first_logout = await client.post("/api/v1/auth/logout", headers=headers)
                    assert first_logout.status_code == 200

                    second_logout = await client.post("/api/v1/auth/logout", headers=headers)
                    assert second_logout.status_code == 401
                    assert second_logout.json()["code"] == "UNAUTHORIZED"
        finally:
            test_app.dependency_overrides.clear()
            async with pg_engine.begin() as conn:
                await conn.execute(
                    text(
                        "TRUNCATE TABLE messages, conversations, user_settings, users "
                        "RESTART IDENTITY CASCADE"
                    )
                )
