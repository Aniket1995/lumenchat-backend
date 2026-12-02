"""Unit tests for ``app/api/health.py`` liveness and readiness probes."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from redis.exceptions import ConnectionError as RedisConnectionError

from app.api.health import HealthLiveResponse, HealthReadyResponse
from app.core.config import Settings, get_settings
from app.core.dependencies import get_cache_service, get_llm_provider
from app.db.session import get_db_session
from app.events.cache import CacheService
from app.llm.base import BaseLLMProvider, LLMChunk, LLMModelInfo
from app.main import create_app


class _OkSession:
    """Minimal async session stub succeeding on ``SELECT 1``."""

    async def execute(self, _statement: Any) -> int:
        return 1

    async def rollback(self) -> None:
        return None


class _FailingSession:
    """Minimal async session stub simulating a database outage and rollback error."""

    async def execute(self, _statement: Any) -> int:
        raise OSError("Simulated PostgreSQL connection failure")

    async def rollback(self) -> None:
        raise OSError("Simulated rollback failure")


class _HealthyRedis:
    """Minimal async Redis stub succeeding on ``PING``."""

    async def ping(self) -> bool:
        return True


class _FailingRedis:
    """Minimal async Redis stub failing on ``PING``."""

    async def ping(self) -> bool:
        raise RedisConnectionError("Simulated Redis failure")


class _RaisingCacheService(CacheService):
    """CacheService subclass raising unexpectedly from ``is_redis_healthy``."""

    async def is_redis_healthy(self) -> bool:
        raise RuntimeError("Unexpected cache client error")


class _RaisingLLMProvider(BaseLLMProvider):
    """LLM provider stub raising unexpectedly from ``health_check``."""

    @property
    def provider_name(self) -> str:
        return "ollama"

    async def stream_chat(
        self,
        *,
        messages: Any,
        model: str,
        temperature: float = 0.7,
        enable_thinking: bool = False,
        tools: Any = None,
        num_ctx: int | None = None,
    ) -> AsyncIterator[LLMChunk]:
        if False:
            yield LLMChunk(kind="done")

    async def list_models(self) -> list[LLMModelInfo]:
        return []

    async def health_check(self) -> bool:
        raise RuntimeError("Unexpected LLM probe error")


def _make_unit_app(
    *,
    session_obj: Any,
    cache_obj: CacheService,
    llm_obj: BaseLLMProvider,
) -> FastAPI:
    """Build a test FastAPI app with mocked DB, cache, and LLM dependencies."""
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="health-unit-test-secret-key-32-chars",
        LLM_PROVIDER="mock",
    )
    app = create_app(settings=test_settings)

    async def _override_db() -> AsyncIterator[Any]:
        yield session_obj

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_db_session] = _override_db
    app.dependency_overrides[get_cache_service] = lambda: cache_obj
    app.dependency_overrides[get_llm_provider] = lambda: llm_obj
    return app


class TestHealthUnit:
    """Pure unit tests for ``/health/live`` and ``/health/ready``."""

    async def test_health_live_schema_and_response(self) -> None:
        """Liveness probe returns HTTP 200 and ``{"status": "ok"}``."""
        cache = CacheService(redis_client=_HealthyRedis())
        app = _make_unit_app(
            session_obj=_OkSession(),
            cache_obj=cache,
            llm_obj=_RaisingLLMProvider(),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp = await client.get("/health/live")

        assert resp.status_code == 200
        assert resp.json() == HealthLiveResponse().model_dump()

    async def test_health_ready_handles_unexpected_probe_exceptions(self) -> None:
        """Unexpected errors in Redis/LLM probes degrade gracefully without 500."""
        app = _make_unit_app(
            session_obj=_OkSession(),
            cache_obj=_RaisingCacheService(redis_client=_HealthyRedis()),
            llm_obj=_RaisingLLMProvider(),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp = await client.get("/health/ready")

        assert resp.status_code == 200
        body = resp.json()
        assert body == HealthReadyResponse(
            status="ready",
            postgres=True,
            redis="fallback",
            llm="unreachable",
        ).model_dump()

    async def test_health_ready_returns_503_when_db_and_rollback_fail(self) -> None:
        """Simulated DB failure + rollback failure still returns clean 503 degraded JSON."""
        cache = CacheService(redis_client=_FailingRedis())
        app = _make_unit_app(
            session_obj=_FailingSession(),
            cache_obj=cache,
            llm_obj=_RaisingLLMProvider(),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp = await client.get("/health/ready")

        assert resp.status_code == 503
        assert resp.json() == {
            "status": "degraded",
            "postgres": False,
            "redis": "fallback",
            "llm": "unreachable",
        }

    async def test_health_ready_logs_exception_type_on_empty_timeout_error(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Readiness warning logs include ``TimeoutError`` even when ``str(exc)`` is empty."""

        class _TimeoutSession:
            async def execute(self, _statement: Any) -> int:
                raise TimeoutError()

            async def rollback(self) -> None:
                return None

        class _TimeoutCacheService(CacheService):
            async def is_redis_healthy(self) -> bool:
                raise TimeoutError()

        class _TimeoutLLMProvider(_RaisingLLMProvider):
            async def health_check(self) -> bool:
                raise TimeoutError()

        app = _make_unit_app(
            session_obj=_TimeoutSession(),
            cache_obj=_TimeoutCacheService(redis_client=_HealthyRedis()),
            llm_obj=_TimeoutLLMProvider(),
        )
        # WHY: create_app() -> configure_logging() clears root handlers including pytest's
        # caplog handler; re-attach caplog.handler to "app" for this test only.
        app_logger = logging.getLogger("app")
        app_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.WARNING, logger="app"):
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app),
                    base_url="http://testserver",
                ) as client:
                    resp = await client.get("/health/ready")
        finally:
            app_logger.removeHandler(caplog.handler)

        assert resp.status_code == 503
        messages = [rec.getMessage() for rec in caplog.records]
        assert any("PostgreSQL readiness check failed (TimeoutError):" in m for m in messages)
        assert any("Redis readiness check failed (TimeoutError):" in m for m in messages)
        assert any("LLM readiness check failed (TimeoutError):" in m for m in messages)
