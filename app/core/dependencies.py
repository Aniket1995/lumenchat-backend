"""FastAPI dependency providers for authentication, revocation, and services."""

from __future__ import annotations

import logging

from fastapi import Depends, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMProviderError, RateLimitError, UnauthorizedError
from app.core.rate_limiter import (
    RateLimitResult,
    SlidingWindowRateLimiter,
    extract_client_ip,
)
from app.core.security import (
    TokenPayload,
    TokenRevocationStore,
    decode_access_token,
    get_token_revocation_store,
)
from app.db.session import get_db_session
from app.events.cache import CacheService
from app.llm.base import BaseLLMProvider
from app.llm.mock_provider import MockLLMProvider
from app.llm.ollama_provider import OllamaProvider
from app.models.user import User
from app.repositories.attachment_repository import AttachmentRepository
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.message_repository import MessageRepository
from app.repositories.settings_repository import SettingsRepository
from app.repositories.user_repository import UserRepository
from app.services.attachment_service import AttachmentService
from app.services.auth_service import AuthService
from app.services.chat_stream_service import ChatStreamService
from app.services.conversation_service import ConversationService
from app.services.export_service import ExportService
from app.services.message_service import MessageService
from app.services.settings_service import SettingsService

# WHY: auto_error=False lets our global AppException handler format missing-header
# 401s into the standard {detail, code, request_id} JSON envelope instead of
# Starlette/FastAPI's default HTTPBearer 403/401 behavior.
_bearer_scheme = HTTPBearer(auto_error=False)
logger = logging.getLogger(__name__)


def get_cache_service(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> CacheService:
    """Return the app-scoped ``CacheService`` singleton, creating lazily if needed.

    WHY: Tests using ``httpx.ASGITransport`` do not trigger ASGI lifespan events,
    so lazy attachment to ``request.app.state`` ensures both lifespan-managed
    processes and test apps share one ``CacheService`` instance.
    """
    cache: CacheService | None = getattr(request.app.state, "cache_service", None)
    if cache is None:
        cache = CacheService.from_settings(settings)
        request.app.state.cache_service = cache
    return cache


def get_rate_limiter(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> SlidingWindowRateLimiter:
    """Return the app-scoped ``SlidingWindowRateLimiter`` singleton, creating lazily.

    WHY: Tests using ``httpx.ASGITransport`` skip ASGI lifespan hooks, so lazy
    initialization on ``request.app.state`` keeps rate limiting consistent across
    test and production runtimes.
    """
    limiter: SlidingWindowRateLimiter | None = getattr(
        request.app.state, "rate_limiter", None
    )
    if limiter is None:
        limiter = SlidingWindowRateLimiter.from_settings(settings)
        request.app.state.rate_limiter = limiter
    return limiter


async def rate_limit_auth(
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
    rate_limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> RateLimitResult:
    """Enforce IP-based sliding-window rate limits on ``/api/v1/auth/*`` routes.

    Raises
    ------
    RateLimitError
        With HTTP 429, ``Retry-After``, and ``X-RateLimit-*`` headers when exceeded.
    """
    client_ip = extract_client_ip(request)
    result = await rate_limiter.check(
        f"auth:ip:{client_ip}",
        limit=settings.RATE_LIMIT_AUTH_REQUESTS,
        window_seconds=settings.RATE_LIMIT_AUTH_WINDOW_SECONDS,
    )
    if not result.allowed:
        raise RateLimitError(
            f"Rate limit exceeded. Try again in {result.retry_after} seconds.",
            headers=result.to_429_headers(),
        )
    if rate_limiter.enabled:
        headers = result.to_headers()
        response.headers.update(headers)
        request.state.rate_limit_headers = headers
    return result


def get_active_revocation_store(
    request: Request,
    cache_service: CacheService = Depends(get_cache_service),
    override_store: TokenRevocationStore = Depends(get_token_revocation_store),
) -> TokenRevocationStore:
    """Return the active ``TokenRevocationStore`` (``CacheService`` unless overridden).

    WHY: Existing integration tests override ``get_token_revocation_store`` with an
    isolated ``InMemoryTokenRevocationStore``. Respecting that override keeps legacy
    fixtures intact while routing normal traffic through ``CacheService``.
    """
    if get_token_revocation_store in request.app.dependency_overrides:
        return override_store
    return cache_service


async def get_current_token_payload(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
    settings: Settings = Depends(get_settings),
    revocation_store: TokenRevocationStore = Depends(get_active_revocation_store),
) -> TokenPayload:
    """Validate the Bearer JWT, check ``jti`` revocation, and return its claims.

    Raises
    ------
    UnauthorizedError
        If the Authorization header is missing, malformed, expired, invalid, or revoked.
    """
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        logger.warning("Missing or malformed Bearer credentials")
        raise UnauthorizedError("Authentication required")

    payload = decode_access_token(credentials.credentials, settings=settings)
    if await revocation_store.is_revoked(payload.jti):
        logger.warning("Rejected revoked JWT sub=%s jti=%s", payload.sub, payload.jti)
        raise UnauthorizedError("Token has been revoked")
    return payload


async def get_current_user(
    token_payload: TokenPayload = Depends(get_current_token_payload),
    session: AsyncSession = Depends(get_db_session),
) -> User:
    """Resolve the active ``User`` owning the validated Bearer JWT.

    Raises
    ------
    UnauthorizedError
        If the referenced user no longer exists or is inactive.
    """
    user = await UserRepository(session).get_by_id(token_payload.sub)
    if user is None or not user.is_active:
        logger.warning("Rejected JWT for missing or inactive user_id=%s", token_payload.sub)
        raise UnauthorizedError("User not found or inactive")
    return user


def get_auth_service(
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    revocation_store: TokenRevocationStore = Depends(get_active_revocation_store),
) -> AuthService:
    """Construct a request-scoped ``AuthService`` instance."""
    return AuthService(
        user_repo=UserRepository(session),
        settings=settings,
        revocation_store=revocation_store,
        commit=session.commit,
    )


def get_settings_service(
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    cache_service: CacheService = Depends(get_cache_service),
) -> SettingsService:
    """Construct a request-scoped ``SettingsService`` instance."""
    return SettingsService(
        settings_repo=SettingsRepository(session),
        app_settings=settings,
        cache_service=cache_service,
        commit=session.commit,
    )


def get_conversation_service(
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    cache_service: CacheService = Depends(get_cache_service),
) -> ConversationService:
    """Construct a request-scoped ``ConversationService`` instance."""
    attachment_repo = AttachmentRepository(session)
    return ConversationService(
        conversation_repo=ConversationRepository(session),
        settings_repo=SettingsRepository(session),
        app_settings=settings,
        cache_service=cache_service,
        commit=session.commit,
        attachment_repo=attachment_repo,
        attachment_service=AttachmentService(
            attachment_repo=attachment_repo,
            app_settings=settings,
            commit=session.commit,
        ),
    )


def get_export_service(
    session: AsyncSession = Depends(get_db_session),
) -> ExportService:
    """Construct a request-scoped ``ExportService`` instance."""
    return ExportService(
        conversation_repo=ConversationRepository(session),
    )


def get_message_service(
    session: AsyncSession = Depends(get_db_session),
    cache_service: CacheService = Depends(get_cache_service),
) -> MessageService:
    """Construct a request-scoped ``MessageService`` instance."""
    return MessageService(
        message_repo=MessageRepository(session),
        conversation_repo=ConversationRepository(session),
        cache_service=cache_service,
        commit=session.commit,
    )


def get_attachment_service(
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
) -> AttachmentService:
    """Construct a request-scoped ``AttachmentService`` instance."""
    return AttachmentService(
        attachment_repo=AttachmentRepository(session),
        app_settings=settings,
        commit=session.commit,
    )


def build_llm_provider(settings: Settings) -> BaseLLMProvider:
    """Instantiate the configured ``BaseLLMProvider`` (``ollama`` or ``mock``).

    Raises
    ------
    LLMProviderError
        If ``settings.LLM_PROVIDER`` is not a recognized provider identifier.
    """
    provider_name = settings.LLM_PROVIDER.strip().lower()
    if provider_name == "mock":
        return MockLLMProvider(default_model=settings.OLLAMA_DEFAULT_MODEL)
    if provider_name == "ollama":
        return OllamaProvider(settings=settings)
    raise LLMProviderError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER!r}")


def get_llm_provider(
    settings: Settings = Depends(get_settings),
) -> BaseLLMProvider:
    """FastAPI dependency returning the configured ``BaseLLMProvider`` instance."""
    return build_llm_provider(settings)


def get_chat_stream_service(
    session: AsyncSession = Depends(get_db_session),
    settings: Settings = Depends(get_settings),
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
    cache_service: CacheService = Depends(get_cache_service),
) -> ChatStreamService:
    """Construct a request-scoped ``ChatStreamService`` instance."""
    attachment_service = AttachmentService(
        attachment_repo=AttachmentRepository(session),
        app_settings=settings,
        commit=session.commit,
    )
    return ChatStreamService(
        conversation_repo=ConversationRepository(session),
        message_repo=MessageRepository(session),
        settings_repo=SettingsRepository(session),
        llm_provider=llm_provider,
        app_settings=settings,
        commit=session.commit,
        cache_service=cache_service,
        attachment_service=attachment_service,
    )


async def rate_limit_chat(
    request: Request,
    response: Response,
    current_user: User = Depends(get_current_user),
    settings: Settings = Depends(get_settings),
    rate_limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> RateLimitResult:
    """Enforce user-scoped sliding-window rate limits on chat/regenerate routes.

    Raises
    ------
    RateLimitError
        With HTTP 429, ``Retry-After``, and ``X-RateLimit-*`` headers when exceeded.
    """
    result = await rate_limiter.check(
        f"user:{current_user.id}",
        limit=settings.RATE_LIMIT_CHAT_REQUESTS,
        window_seconds=settings.RATE_LIMIT_CHAT_WINDOW_SECONDS,
    )
    if not result.allowed:
        raise RateLimitError(
            f"Rate limit exceeded. Try again in {result.retry_after} seconds.",
            headers=result.to_429_headers(),
        )
    if rate_limiter.enabled:
        headers = result.to_headers()
        response.headers.update(headers)
        request.state.rate_limit_headers = headers
    return result
