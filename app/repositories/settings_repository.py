"""Per-user settings data-access repository."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import UserSettings

_UPDATABLE_FIELDS: frozenset[str] = frozenset(
    {
        "theme_mode",
        "default_model",
        "system_prompt",
        "temperature",
        "stream_responses",
        "enable_thinking",
    }
)


class SettingsRepository:
    """Async SQLAlchemy repository for ``UserSettings`` rows scoped by ``user_id``."""

    def __init__(self, session: AsyncSession) -> None:
        """Bind the repository to a request-scoped ``AsyncSession``."""
        self._session = session

    async def get_by_user_id(self, user_id: uuid.UUID) -> UserSettings | None:
        """Return the ``UserSettings`` row owned by ``user_id``, or ``None``."""
        # WHY: Settings are 1:1 with User; always filter strictly by user_id to
        # prevent any cross-tenant leakage.
        stmt = select(UserSettings).where(UserSettings.user_id == user_id)
        return await self._session.scalar(stmt)

    async def create_default_for_user(
        self,
        user_id: uuid.UUID,
        *,
        default_model: str = "gemma4:e2b",
    ) -> UserSettings:
        """Create and persist a default ``UserSettings`` row for ``user_id``."""
        settings = UserSettings(
            user_id=user_id,
            default_model=default_model,
        )
        self._session.add(settings)
        await self._session.flush()
        await self._session.refresh(settings)
        return settings

    async def upsert_for_user(
        self,
        user_id: uuid.UUID,
        updates: dict[str, Any],
        *,
        default_model: str = "gemma4:e2b",
    ) -> UserSettings:
        """Apply partial ``updates`` to ``user_id``'s settings, creating defaults if absent.

        Raises
        ------
        ValueError
            If ``updates`` contains any field outside the allowlisted settings columns.
        """
        for field in updates:
            if field not in _UPDATABLE_FIELDS:
                raise ValueError(f"Unsupported settings field: {field}")

        settings = await self.get_by_user_id(user_id)
        if settings is None:
            init_kwargs: dict[str, Any] = {"default_model": default_model, **updates}
            settings = UserSettings(user_id=user_id, **init_kwargs)
            self._session.add(settings)
            await self._session.flush()
            await self._session.refresh(settings)
            return settings

        if not updates:
            return settings

        for field, value in updates.items():
            setattr(settings, field, value)

        await self._session.flush()
        await self._session.refresh(settings)
        return settings
