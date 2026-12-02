"""Business logic for retrieving and partially updating per-user settings."""

from __future__ import annotations

import logging
import uuid
from typing import Literal

from pydantic import ValidationError as PydanticValidationError

from app.core.config import Settings
from app.events.cache import (
    SETTINGS_CACHE_TTL_SECONDS,
    CacheService,
    settings_cache_key,
)
from app.repositories.settings_repository import SettingsRepository
from app.schemas.settings import SettingsOut, SettingsUpdate
from app.services.transaction import CommitCallback, maybe_commit

logger = logging.getLogger(__name__)
CacheStatus = Literal["hit", "miss"]


class SettingsService:
    """Service coordinating per-user UI and LLM settings reads, caching, and updates."""

    def __init__(
        self,
        settings_repo: SettingsRepository,
        app_settings: Settings,
        cache_service: CacheService | None = None,
        *,
        commit: CommitCallback | None = None,
    ) -> None:
        """Initialize ``SettingsService`` with repository, config, and optional cache."""
        self._settings_repo = settings_repo
        self._app_settings = app_settings
        self._cache = cache_service
        self._commit = commit
        self.last_cache_status: CacheStatus = "miss"

    async def get_settings_with_status(
        self,
        user_id: uuid.UUID,
    ) -> tuple[SettingsOut, CacheStatus]:
        """Return ``(SettingsOut, cache_status)`` using ``v1:settings:{user_id}``."""
        cache_key = settings_cache_key(user_id)
        if self._cache is not None:
            cached = await self._cache.get_json(cache_key)
            if cached is not None:
                try:
                    settings_out = SettingsOut.model_validate(cached)
                    self.last_cache_status = "hit"
                    logger.debug("Settings cache hit user_id=%s", user_id)
                    return settings_out, "hit"
                except PydanticValidationError:
                    # WHY: Treat schema-drifted/corrupt cache entries as a miss so DB
                    # remains the authoritative source of truth.
                    logger.warning("Settings cache payload invalid for user_id=%s", user_id)

        user_settings = await self._settings_repo.get_by_user_id(user_id)
        if user_settings is None:
            # WHY: Auto-create defaults on read for resilience in case an account
            # was created via migrations/seeds or legacy scripts without UserSettings.
            user_settings = await self._settings_repo.create_default_for_user(
                user_id,
                default_model=self._app_settings.OLLAMA_DEFAULT_MODEL,
            )
            await maybe_commit(self._commit)
            logger.info("Auto-created default UserSettings for user_id=%s", user_id)

        settings_out = SettingsOut.model_validate(user_settings)
        if self._cache is not None:
            await self._cache.set_json(
                cache_key,
                settings_out.model_dump(mode="json"),
                SETTINGS_CACHE_TTL_SECONDS,
            )
        self.last_cache_status = "miss"
        return settings_out, "miss"

    async def get_settings(self, user_id: uuid.UUID) -> SettingsOut:
        """Return settings for ``user_id``, auto-creating defaults if missing."""
        settings_out, _status = await self.get_settings_with_status(user_id)
        return settings_out

    async def update_settings(
        self,
        user_id: uuid.UUID,
        payload: SettingsUpdate,
    ) -> SettingsOut:
        """Apply partial ``payload`` updates to ``user_id``'s settings and invalidate cache.

        Only fields explicitly provided in ``payload`` (including explicit
        ``system_prompt=None`` clears) are modified; omitted fields remain untouched.
        """
        # WHY: exclude_unset=True distinguishes omitted fields from explicit
        # system_prompt=null clears recorded in payload.model_fields_set.
        updates = payload.model_dump(exclude_unset=True)
        updated = await self._settings_repo.upsert_for_user(
            user_id,
            updates,
            default_model=self._app_settings.OLLAMA_DEFAULT_MODEL,
        )
        await maybe_commit(self._commit)
        if self._cache is not None:
            await self._cache.delete(settings_cache_key(user_id))
        logger.info(
            "Updated settings user_id=%s fields=%s",
            user_id,
            sorted(updates.keys()),
        )
        return SettingsOut.model_validate(updated)
