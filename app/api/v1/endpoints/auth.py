"""Authentication HTTP endpoints (`/api/v1/auth/*`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from app.core.dependencies import (
    get_auth_service,
    get_current_token_payload,
    get_current_user,
    rate_limit_auth,
)
from app.core.security import TokenPayload
from app.models.user import User
from app.schemas.auth import (
    AuthTokenResponse,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
    UserOut,
)
from app.services.auth_service import AuthService

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(rate_limit_auth)],
)
async def register(
    payload: RegisterRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    """Register a new user account, create default settings, and return a Bearer token."""
    return await auth_service.register(payload)


@router.post(
    "/login",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_auth)],
)
async def login(
    payload: LoginRequest,
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthTokenResponse:
    """Authenticate an existing user and return a fresh Bearer access token."""
    return await auth_service.login(payload)


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_auth)],
)
async def logout(
    token_payload: TokenPayload = Depends(get_current_token_payload),
    auth_service: AuthService = Depends(get_auth_service),
) -> LogoutResponse:
    """Revoke the caller's current JWT ``jti`` until its expiration time."""
    await auth_service.logout(token_payload)
    return LogoutResponse()


@router.get(
    "/me",
    response_model=UserOut,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_auth)],
)
async def read_current_user(
    current_user: User = Depends(get_current_user),
) -> UserOut:
    """Return the authenticated user's profile."""
    return UserOut.model_validate(current_user)
