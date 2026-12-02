"""FastAPI application factory, CORS configuration, and global exception handlers."""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.health import router as health_router
from app.api.v1.router import api_v1_router
from app.core.config import Settings, get_settings
from app.core.exceptions import AppException
from app.core.logging import RequestIDMiddleware, configure_logging, get_request_id
from app.core.rate_limiter import SlidingWindowRateLimiter
from app.events.cache import CacheService

logger = logging.getLogger(__name__)

_HTTP_STATUS_CODES: dict[int, str] = {
    400: "BAD_REQUEST",
    401: "UNAUTHORIZED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    405: "METHOD_NOT_ALLOWED",
    409: "CONFLICT",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMIT_EXCEEDED",
}

_EXPOSED_HEADERS: list[str] = [
    "X-Request-ID",
    "X-RateLimit-Limit",
    "X-RateLimit-Remaining",
    "X-RateLimit-Reset",
    "Retry-After",
    "Content-Disposition",
]


def _resolve_request_id(request: Request) -> str:
    """Resolve the active request ID from request.state, ContextVar, or header."""
    state_id = getattr(request.state, "request_id", None)
    if isinstance(state_id, str) and state_id:
        return state_id
    ctx_id = get_request_id()
    if ctx_id and ctx_id != "-":
        return ctx_id
    header_id = request.headers.get("X-Request-ID", "").strip()
    return header_id if header_id else str(uuid.uuid4())


def _error_response(
    *,
    request: Request,
    status_code: int,
    detail: str,
    code: str,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build the standardized JSON error envelope ``{detail, code, request_id}``."""
    request_id = _resolve_request_id(request)
    merged_headers = dict(headers or {})
    state_rate_headers = getattr(request.state, "rate_limit_headers", None)
    if isinstance(state_rate_headers, dict):
        for header_name, header_val in state_rate_headers.items():
            merged_headers.setdefault(header_name, header_val)
    # WHY: Unhandled 500s are caught by Starlette's outer ServerErrorMiddleware, so
    # attaching X-Request-ID directly guarantees header parity on 500 responses too.
    merged_headers.setdefault("X-Request-ID", request_id)
    return JSONResponse(
        status_code=status_code,
        content={
            "detail": detail,
            "code": code,
            "request_id": request_id,
        },
        headers=merged_headers,
    )


def _register_exception_handlers(app: FastAPI) -> None:
    """Attach global handlers normalizing all error paths into one JSON envelope."""

    @app.exception_handler(AppException)
    async def handle_app_exception(request: Request, exc: AppException) -> JSONResponse:
        logger.warning(
            "Application error status=%s code=%s path=%s detail=%s",
            exc.status_code,
            exc.code,
            request.url.path,
            exc.detail,
        )
        return _error_response(
            request=request,
            status_code=exc.status_code,
            detail=exc.detail,
            code=exc.code,
            headers=exc.headers,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        code = _HTTP_STATUS_CODES.get(exc.status_code, f"HTTP_{exc.status_code}")
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        headers = dict(exc.headers) if exc.headers else None
        logger.warning(
            "HTTP error status=%s code=%s path=%s detail=%s",
            exc.status_code,
            code,
            request.url.path,
            detail,
        )
        return _error_response(
            request=request,
            status_code=exc.status_code,
            detail=detail,
            code=code,
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_exception(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        parts: list[str] = []
        for err in exc.errors():
            loc = ".".join(str(segment) for segment in err.get("loc", ()))
            msg = err.get("msg", "Invalid value")
            parts.append(f"{loc}: {msg}" if loc else msg)
        detail = "; ".join(parts) if parts else "Request validation failed"
        logger.warning(
            "Validation error status=422 path=%s detail=%s",
            request.url.path,
            detail,
        )
        return _error_response(
            request=request,
            status_code=422,
            detail=detail,
            code="VALIDATION_ERROR",
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        request_id = _resolve_request_id(request)
        logger.exception("Unhandled server exception (request_id=%s)", request_id, exc_info=exc)
        return _error_response(
            request=request,
            status_code=500,
            detail="Internal server error",
            code="INTERNAL_SERVER_ERROR",
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance.

    Parameters
    ----------
    settings:
        Optional explicit ``Settings`` override (primarily for unit/integration tests).
    """
    active_settings = settings or get_settings()
    configure_logging(active_settings.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        """Manage startup/shutdown of ``CacheService`` and ``SlidingWindowRateLimiter``."""
        if getattr(app_instance.state, "cache_service", None) is None:
            app_instance.state.cache_service = CacheService.from_settings(active_settings)
        if getattr(app_instance.state, "rate_limiter", None) is None:
            app_instance.state.rate_limiter = SlidingWindowRateLimiter.from_settings(
                active_settings
            )
        try:
            yield
        finally:
            rate_limiter = getattr(app_instance.state, "rate_limiter", None)
            if isinstance(rate_limiter, SlidingWindowRateLimiter):
                await rate_limiter.close()
            cache_service = getattr(app_instance.state, "cache_service", None)
            if isinstance(cache_service, CacheService):
                await cache_service.close()

    application = FastAPI(
        title=active_settings.APP_NAME,
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = active_settings

    # Registration order: RequestIDMiddleware runs inside CORSMiddleware so CORS
    # headers also wrap responses generated by inner middleware/routers.
    application.add_middleware(RequestIDMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=_EXPOSED_HEADERS,
    )

    _register_exception_handlers(application)
    application.include_router(health_router)
    application.include_router(api_v1_router, prefix="/api/v1")

    return application


app = create_app()
