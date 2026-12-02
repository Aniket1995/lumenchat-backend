"""Authentication business logic for registration, login, and token revocation."""

from __future__ import annotations

import logging

from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.exceptions import ConflictError, ForbiddenError, UnauthorizedError
from app.core.security import (
    TokenPayload,
    TokenRevocationStore,
    create_access_token,
    hash_password,
    verify_password,
)
from app.events.cache import CacheService
from app.repositories.user_repository import UserRepository
from app.schemas.auth import AuthTokenResponse, LoginRequest, RegisterRequest, UserOut
from app.services.transaction import CommitCallback, maybe_commit

logger = logging.getLogger(__name__)


class AuthService:
    """Service coordinating user registration, credential login, and JWT logout."""

    def __init__(
        self,
        user_repo: UserRepository,
        settings: Settings,
        revocation_store: TokenRevocationStore | None = None,
        *,
        cache_service: CacheService | None = None,
        commit: CommitCallback | None = None,
    ) -> None:
        """Initialize ``AuthService`` with repository, settings, and revocation store."""
        active_store: TokenRevocationStore | None = (
            cache_service if cache_service is not None else revocation_store
        )
        if active_store is None:
            raise ValueError("Either revocation_store or cache_service must be provided")
        self._user_repo = user_repo
        self._settings = settings
        self._revocation_store = active_store
        self._commit = commit

    async def register(self, payload: RegisterRequest) -> AuthTokenResponse:
        """Register a new user with default settings and issue a Bearer access token.

        Raises
        ------
        ConflictError
            If an account with the normalized email address already exists.
        """
        normalized_email = str(payload.email).strip().lower()
        existing = await self._user_repo.get_by_email(normalized_email)
        if existing is not None:
            logger.warning("Registration conflict for email=%s", normalized_email)
            raise ConflictError("Email is already registered")

        hashed_pw = hash_password(payload.password)
        try:
            user = await self._user_repo.create_user_with_default_settings(
                email=normalized_email,
                username=payload.username,
                hashed_password=hashed_pw,
                default_model=self._settings.OLLAMA_DEFAULT_MODEL,
            )
            await maybe_commit(self._commit)
        except IntegrityError as exc:
            # WHY: Concurrent registration requests for the same email can pass the
            # pre-check simultaneously and hit PostgreSQL's unique constraint.
            logger.warning("Registration integrity conflict for email=%s", normalized_email)
            raise ConflictError("Email is already registered") from exc

        token, jti, _expires_at = create_access_token(user.id, settings=self._settings)
        logger.info("User registered user_id=%s jti=%s", user.id, jti)
        return AuthTokenResponse(
            access_token=token,
            user=UserOut.model_validate(user),
        )

    async def login(self, payload: LoginRequest) -> AuthTokenResponse:
        """Authenticate user credentials and issue a new Bearer access token.

        Raises
        ------
        UnauthorizedError
            If the email does not exist or the password does not match.
        ForbiddenError
            If the matched user account is marked inactive.
        """
        normalized_email = str(payload.email).strip().lower()
        user = await self._user_repo.get_by_email(normalized_email)
        if user is None or not verify_password(payload.password, user.hashed_password):
            logger.warning("Failed login attempt for email=%s", normalized_email)
            raise UnauthorizedError("Invalid email or password")

        if not user.is_active:
            logger.warning("Blocked login for inactive user_id=%s", user.id)
            raise ForbiddenError("User account is inactive")

        token, jti, _expires_at = create_access_token(user.id, settings=self._settings)
        logger.info("User logged in user_id=%s jti=%s", user.id, jti)
        return AuthTokenResponse(
            access_token=token,
            user=UserOut.model_validate(user),
        )

    async def logout(self, token_payload: TokenPayload) -> None:
        """Revoke the caller's current JWT ``jti`` until its ``exp`` timestamp."""
        await self._revocation_store.revoke(token_payload.jti, token_payload.exp)
        logger.info("Revoked JWT user_id=%s jti=%s", token_payload.sub, token_payload.jti)
