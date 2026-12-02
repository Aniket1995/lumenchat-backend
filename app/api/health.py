"""Health and readiness probe endpoints (``/health/live`` and ``/health/ready``).

Exposes a zero-dependency liveness probe for container/process orchestration and
a dependency-aware readiness probe checking PostgreSQL connectivity, fail-open
Redis/TTLCache status, and configured LLM provider reachability.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal

from fastapi import APIRouter, Depends, Response, status
from pydantic import BaseModel

from app.core.dependencies import get_cache_service, get_llm_provider
from app.db.session import get_db_session, ping_database
from app.events.cache import CacheService
from app.llm.base import BaseLLMProvider

logger = logging.getLogger(__name__)

_PROBE_TIMEOUT_SECONDS = 2.0

router = APIRouter(prefix="/health", tags=["health"])


class HealthLiveResponse(BaseModel):
    """Response payload for ``GET /health/live``."""

    status: Literal["ok"] = "ok"


class HealthReadyResponse(BaseModel):
    """Response payload for ``GET /health/ready`` aligned with ``HLD-BACKEND.md``."""

    status: Literal["ready", "degraded"]
    postgres: bool
    redis: str
    llm: str


async def _check_postgres(session: Any) -> bool:
    """Verify PostgreSQL connectivity via ``app.db.session.ping_database``."""
    return await ping_database(session, timeout_seconds=_PROBE_TIMEOUT_SECONDS)


async def _check_redis(cache_service: CacheService) -> str:
    """Check primary Redis health and report ``ok`` or ``fallback``."""
    try:
        if await asyncio.wait_for(
            cache_service.is_redis_healthy(),
            timeout=_PROBE_TIMEOUT_SECONDS,
        ):
            return "ok"
    except Exception as exc:
        logger.warning("Redis readiness check failed (%s): %s", type(exc).__name__, exc)
    # WHY: CacheService fails open to bounded in-memory TTLCache on Redis outage,
    # so Redis unavailability is reported as "fallback" without failing readiness.
    return "fallback"


async def _check_llm(llm_provider: BaseLLMProvider) -> str:
    """Report LLM provider reachability (``mock``, ``ok``, or ``unreachable``)."""
    if llm_provider.provider_name == "mock":
        return "mock"
    try:
        # WHY: OllamaProvider defaults to OLLAMA_TIMEOUT_SECONDS (120s) for
        # generation; cap the readiness probe so dropped packets return quickly.
        if await asyncio.wait_for(
            llm_provider.health_check(),
            timeout=_PROBE_TIMEOUT_SECONDS,
        ):
            return "ok"
    except Exception as exc:
        logger.warning("LLM readiness check failed (%s): %s", type(exc).__name__, exc)
    return "unreachable"


@router.get(
    "/live",
    response_model=HealthLiveResponse,
    status_code=status.HTTP_200_OK,
)
async def health_live() -> HealthLiveResponse:
    """Lightweight liveness probe indicating the ASGI process is responsive."""
    return HealthLiveResponse()


@router.get(
    "/ready",
    response_model=HealthReadyResponse,
    responses={
        status.HTTP_200_OK: {"model": HealthReadyResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": HealthReadyResponse},
    },
)
async def health_ready(
    response: Response,
    session: Any = Depends(get_db_session),
    cache_service: CacheService = Depends(get_cache_service),
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
) -> HealthReadyResponse:
    """Check PostgreSQL, Redis/TTLCache fallback, and LLM reachability.

    Returns HTTP ``200`` with ``status="ready"`` when PostgreSQL is reachable,
    or HTTP ``503`` with ``status="degraded"`` when PostgreSQL is unavailable.
    """
    postgres_ok = await _check_postgres(session)
    redis_status = await _check_redis(cache_service)
    llm_status = await _check_llm(llm_provider)

    # WHY: PostgreSQL is the sole hard dependency for auth, conversations, and
    # persistence. Redis degrades fail-open to TTLCache, and an unreachable
    # Ollama daemon still allows auth/history/export/models endpoints to serve.
    is_ready = postgres_ok
    response.status_code = (
        status.HTTP_200_OK if is_ready else status.HTTP_503_SERVICE_UNAVAILABLE
    )
    return HealthReadyResponse(
        status="ready" if is_ready else "degraded",
        postgres=postgres_ok,
        redis=redis_status,
        llm=llm_status,
    )
