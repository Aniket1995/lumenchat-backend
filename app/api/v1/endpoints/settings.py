"""User settings HTTP endpoints (`/api/v1/settings`)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from app.core.dependencies import get_current_user, get_settings_service
from app.models.user import User
from app.schemas.settings import SettingsOut, SettingsUpdate
from app.services.settings_service import SettingsService

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get(
    "",
    response_model=SettingsOut,
    status_code=status.HTTP_200_OK,
)
async def read_settings(
    current_user: User = Depends(get_current_user),
    settings_service: SettingsService = Depends(get_settings_service),
) -> SettingsOut:
    """Return the authenticated user's persistent UI and LLM settings."""
    return await settings_service.get_settings(current_user.id)


@router.patch(
    "",
    response_model=SettingsOut,
    status_code=status.HTTP_200_OK,
)
async def update_settings(
    payload: SettingsUpdate,
    current_user: User = Depends(get_current_user),
    settings_service: SettingsService = Depends(get_settings_service),
) -> SettingsOut:
    """Partially update the authenticated user's settings."""
    return await settings_service.update_settings(current_user.id, payload)
