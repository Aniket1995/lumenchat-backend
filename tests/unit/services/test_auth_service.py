"""Unit tests for ``AuthService`` using mocked repository and revocation store."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.exc import IntegrityError

from app.core.config import Settings
from app.core.exceptions import ConflictError, ForbiddenError, UnauthorizedError
from app.core.security import (
    InMemoryTokenRevocationStore,
    TokenPayload,
    decode_access_token,
    hash_password,
    verify_password,
)
from app.models.user import User
from app.schemas.auth import LoginRequest, RegisterRequest
from app.services.auth_service import AuthService


def _make_settings() -> Settings:
    """Return isolated ``Settings`` for service unit tests."""
    return Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="service-unit-test-secret-key-32-chars",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
    )


def _make_user(
    *,
    email: str = "alice@example.com",
    username: str = "Alice",
    password: str = "SecretPass123!",
    is_active: bool = True,
) -> User:
    """Build an in-memory ``User`` instance for mocked repository returns."""
    now = datetime.now(UTC)
    return User(
        id=uuid.uuid4(),
        email=email,
        username=username,
        hashed_password=hash_password(password),
        is_active=is_active,
        created_at=now,
        updated_at=now,
    )


class TestAuthService:
    """Unit tests covering register, login, and logout business rules."""

    async def test_register_success_normalizes_email_and_issues_token(self) -> None:
        """Register hashes password, creates user + settings, and returns a valid JWT."""
        settings = _make_settings()
        revocation_store = InMemoryTokenRevocationStore()
        created_user = _make_user(email="alice@example.com", username="Alice")

        user_repo = AsyncMock()
        user_repo.get_by_email.return_value = None
        user_repo.create_user_with_default_settings.return_value = created_user

        service = AuthService(user_repo, settings, revocation_store)
        response = await service.register(
            RegisterRequest(
                email="  Alice@Example.COM ",
                username="  Alice ",
                password="SecretPass123!",
            )
        )

        user_repo.get_by_email.assert_awaited_once_with("alice@example.com")
        call_kwargs = user_repo.create_user_with_default_settings.call_args.kwargs
        assert call_kwargs["email"] == "alice@example.com"
        assert call_kwargs["username"] == "Alice"
        assert call_kwargs["default_model"] == "gemma4:e2b"
        assert call_kwargs["hashed_password"] != "SecretPass123!"
        assert verify_password("SecretPass123!", call_kwargs["hashed_password"]) is True

        assert response.token_type == "bearer"
        assert response.user.id == created_user.id
        assert response.user.email == "alice@example.com"
        decoded = decode_access_token(response.access_token, settings=settings)
        assert decoded.sub == created_user.id

    async def test_register_duplicate_email_raises_conflict(self) -> None:
        """Pre-existing email triggers ``ConflictError`` (HTTP 409)."""
        user_repo = AsyncMock()
        user_repo.get_by_email.return_value = _make_user()

        service = AuthService(user_repo, _make_settings(), InMemoryTokenRevocationStore())
        with pytest.raises(ConflictError, match="already registered"):
            await service.register(
                RegisterRequest(
                    email="alice@example.com",
                    username="Alice",
                    password="SecretPass123!",
                )
            )
        user_repo.create_user_with_default_settings.assert_not_called()

    async def test_register_race_integrity_error_raises_conflict(self) -> None:
        """Concurrent DB unique violation during insert maps to ``ConflictError``."""
        user_repo = AsyncMock()
        user_repo.get_by_email.return_value = None
        user_repo.create_user_with_default_settings.side_effect = IntegrityError(
            "INSERT INTO users ...",
            params={},
            orig=Exception("duplicate key"),
        )

        service = AuthService(user_repo, _make_settings(), InMemoryTokenRevocationStore())
        with pytest.raises(ConflictError, match="already registered"):
            await service.register(
                RegisterRequest(
                    email="race@example.com",
                    username="RaceUser",
                    password="SecretPass123!",
                )
            )

    async def test_login_success_and_error_paths(self) -> None:
        """Login succeeds for active users, rejects bad creds (401) and inactive (403)."""
        settings = _make_settings()
        revocation_store = InMemoryTokenRevocationStore()
        active_user = _make_user(password="CorrectPass123!", is_active=True)

        user_repo = AsyncMock()
        user_repo.get_by_email.return_value = active_user
        service = AuthService(user_repo, settings, revocation_store)

        res = await service.login(
            LoginRequest(email="ALICE@example.com", password="CorrectPass123!")
        )
        assert res.user.id == active_user.id
        assert decode_access_token(res.access_token, settings=settings).sub == active_user.id

        # Wrong password -> 401
        with pytest.raises(UnauthorizedError, match="Invalid email or password"):
            await service.login(
                LoginRequest(email="alice@example.com", password="WrongPassword")
            )

        # Missing user -> 401
        user_repo.get_by_email.return_value = None
        with pytest.raises(UnauthorizedError, match="Invalid email or password"):
            await service.login(
                LoginRequest(email="nobody@example.com", password="CorrectPass123!")
            )

        # Inactive user -> 403
        user_repo.get_by_email.return_value = _make_user(
            password="CorrectPass123!",
            is_active=False,
        )
        with pytest.raises(ForbiddenError, match="inactive"):
            await service.login(
                LoginRequest(email="alice@example.com", password="CorrectPass123!")
            )

    async def test_logout_revokes_token_jti_until_exp(self) -> None:
        """Logout calls ``revocation_store.revoke`` with the token's ``jti`` and ``exp``."""
        revocation_store = AsyncMock()
        service = AuthService(AsyncMock(), _make_settings(), revocation_store)
        payload = TokenPayload(
            sub=uuid.uuid4(),
            jti="jti-logout-123",
            exp=9_999_999_999,
            iat=1_000_000_000,
        )

        await service.logout(payload)
        revocation_store.revoke.assert_awaited_once_with("jti-logout-123", 9_999_999_999)
