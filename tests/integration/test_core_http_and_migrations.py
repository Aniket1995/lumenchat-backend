"""Phase B1 integration tests for CORS, X-Request-ID/500 envelope, lifespan, and Alembic."""

from __future__ import annotations

import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest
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
from app.core.rate_limiter import SlidingWindowRateLimiter
from app.db.seed import seed_database
from app.events.cache import CacheService
from app.main import create_app

_BACKEND_ROOT = Path(__file__).resolve().parents[2]


def _test_db_urls() -> tuple[str, str, str]:
    """Derive test DB URL and admin DSN from configured ``DATABASE_URL``."""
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
async def clean_test_db_url() -> AsyncIterator[str]:
    """Ensure a clean empty test database before and after Alembic migration tests."""
    test_url = await _ensure_test_database_exists()
    engine: AsyncEngine = create_async_engine(test_url, echo=False)
    async with engine.begin() as conn:
        await conn.execute(text("DROP SCHEMA public CASCADE"))
        await conn.execute(text("CREATE SCHEMA public"))
    try:
        yield test_url
    finally:
        async with engine.begin() as conn:
            await conn.execute(text("DROP SCHEMA public CASCADE"))
            await conn.execute(text("CREATE SCHEMA public"))
        await engine.dispose()


class TestCoreHTTPAndMigrationsIntegration:
    """Integration tests covering Phase B1 HTTP middleware, lifespan, and Alembic."""

    async def test_cors_preflight_and_exposed_headers(self) -> None:
        """Preflight OPTIONS and GET enforce ``CORS_ORIGINS`` and expose HLD headers."""
        test_settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="cors-integration-test-secret-32chars",
            CORS_ORIGINS=["http://localhost:5173", "http://localhost:3000"],
        )
        app = create_app(settings=test_settings)
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            preflight = await client.options(
                "/api/v1/conversations",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Authorization,Content-Type",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers["access-control-allow-origin"] == "http://localhost:5173"
            assert preflight.headers["access-control-allow-credentials"] == "true"

            live_ok = await client.get(
                "/health/live",
                headers={"Origin": "http://localhost:3000"},
            )
            assert live_ok.status_code == 200
            assert live_ok.headers["access-control-allow-origin"] == "http://localhost:3000"
            exposed = {
                h.strip()
                for h in live_ok.headers["access-control-expose-headers"].split(",")
            }
            assert {
                "X-Request-ID",
                "X-RateLimit-Limit",
                "X-RateLimit-Remaining",
                "X-RateLimit-Reset",
                "Retry-After",
                "Content-Disposition",
            }.issubset(exposed)

            disallowed = await client.get(
                "/health/live",
                headers={"Origin": "https://attacker.example.com"},
            )
            assert disallowed.status_code == 200
            assert "access-control-allow-origin" not in disallowed.headers

    async def test_request_id_propagation_logging_and_500_envelope(
        self,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """``X-Request-ID`` echoes on 200/404/500 and unhandled 500s return safe JSON."""
        test_settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="request-id-integration-secret-32chars",
        )
        app: FastAPI = create_app(settings=test_settings)

        @app.get("/_integration/boom")
        async def _boom_route() -> None:
            raise RuntimeError("secret-db-password-leak-check")

        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            ok_resp = await client.get(
                "/health/live",
                headers={"X-Request-ID": "int-req-200"},
            )
            not_found = await client.get("/api/v1/does-not-exist")
            boom_resp = await client.get(
                "/_integration/boom",
                headers={"X-Request-ID": "int-req-500"},
            )

        assert ok_resp.status_code == 200
        assert ok_resp.headers["x-request-id"] == "int-req-200"

        gen_id = not_found.headers["x-request-id"]
        assert str(uuid.UUID(gen_id)) == gen_id
        assert not_found.status_code == 404
        assert not_found.json() == {
            "detail": "Not Found",
            "code": "NOT_FOUND",
            "request_id": gen_id,
        }

        assert boom_resp.status_code == 500
        assert boom_resp.headers["x-request-id"] == "int-req-500"
        assert boom_resp.json() == {
            "detail": "Internal server error",
            "code": "INTERNAL_SERVER_ERROR",
            "request_id": "int-req-500",
        }
        assert "secret-db-password-leak-check" not in boom_resp.text
        stdout = capsys.readouterr().out
        assert "HTTP GET /health/live -> 200" in stdout
        assert '"request_id": "int-req-200"' in stdout

    async def test_app_lifespan_initializes_and_closes_cache_and_rate_limiter(self) -> None:
        """ASGI lifespan cleanly attaches and closes ``CacheService`` & rate limiter."""
        test_settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="lifespan-integration-secret-32chars",
        )
        app = create_app(settings=test_settings)
        async with app.router.lifespan_context(app):
            assert isinstance(app.state.cache_service, CacheService)
            assert isinstance(app.state.rate_limiter, SlidingWindowRateLimiter)

    async def test_alembic_upgrade_downgrade_upgrade_and_seed_postgres(
        self,
        clean_test_db_url: str,
    ) -> None:
        """Real Alembic ``upgrade head -> downgrade base -> upgrade head`` + ``seed_database``."""
        import os

        env = dict(os.environ)
        env["DATABASE_URL"] = clean_test_db_url

        def _run_alembic(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-m", "alembic", *args],
                cwd=_BACKEND_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

        up1 = _run_alembic("upgrade", "head")
        assert up1.returncode == 0, f"upgrade head failed:\n{up1.stdout}\n{up1.stderr}"

        engine = create_async_engine(clean_test_db_url, echo=False)
        try:
            async with engine.connect() as conn:
                tables = set(
                    (
                        await conn.scalars(
                            text(
                                "SELECT tablename FROM pg_tables "
                                "WHERE schemaname = 'public'"
                            )
                        )
                    ).all()
                )
                assert {
                    "alembic_version",
                    "users",
                    "user_settings",
                    "conversations",
                    "messages",
                }.issubset(tables)

                indexes = set(
                    (
                        await conn.scalars(
                            text(
                                "SELECT indexname FROM pg_indexes "
                                "WHERE schemaname = 'public'"
                            )
                        )
                    ).all()
                )
                assert {
                    "ix_users_email",
                    "ix_users_email_lower",
                    "ix_conversations_title_lower",
                    "ix_conversations_title_trgm",
                    "ix_conversations_user_pinned_updated",
                    "ix_conversations_user_updated",
                    "ix_messages_conversation_sequence",
                    "ix_messages_conv_visible_seq",
                    "ix_messages_conv_role_seq",
                    "ix_attachments_message_created",
                    "ix_attachments_user_created",
                    "ix_attachments_conversation_id",
                    "ix_attachments_conv_user_storage",
                    "ix_attachments_user_unlinked_created",
                }.issubset(indexes)

            down = _run_alembic("downgrade", "base")
            assert down.returncode == 0, f"downgrade base failed:\n{down.stdout}\n{down.stderr}"

            async with engine.connect() as conn:
                remaining_tables = set(
                    (
                        await conn.scalars(
                            text(
                                "SELECT tablename FROM pg_tables "
                                "WHERE schemaname = 'public'"
                            )
                        )
                    ).all()
                )
                assert remaining_tables == {"alembic_version"}

            up2 = _run_alembic("upgrade", "head")
            assert up2.returncode == 0, f"re-upgrade head failed:\n{up2.stdout}\n{up2.stderr}"

            factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
            async with factory() as session:
                first_seed = await seed_database(session)
                await session.commit()
                second_seed = await seed_database(session)
                await session.commit()

            assert first_seed == {
                "user_created": True,
                "settings_created": True,
                "conversation_created": True,
                "messages_created": 2,
            }
            assert second_seed == {
                "user_created": False,
                "settings_created": False,
                "conversation_created": False,
                "messages_created": 0,
            }
        finally:
            await engine.dispose()
