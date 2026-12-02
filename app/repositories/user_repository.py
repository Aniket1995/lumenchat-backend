"""User and default settings data-access repository."""

from __future__ import annotations

import uuid

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import User, UserSettings


class UserRepository:
    """Async SQLAlchemy repository for ``User`` and initial ``UserSettings`` rows."""

    def __init__(self, session: AsyncSession) -> None:
        """Bind the repository to a request-scoped ``AsyncSession``."""
        self._session = session

    async def get_by_email(self, email: str) -> User | None:
        """Return the ``User`` matching ``email`` case-insensitively, or ``None``."""
        normalized_email = email.strip().lower()
        # WHY: Compare via func.lower() so lookups match even if legacy/seed rows
        # contain mixed-case characters while keeping new inserts lowercased.
        stmt = select(User).where(func.lower(User.email) == normalized_email)
        return await self._session.scalar(stmt)

    async def get_by_id(self, user_id: uuid.UUID) -> User | None:
        """Return the ``User`` matching primary key ``user_id``, or ``None``."""
        stmt = select(User).where(User.id == user_id)
        return await self._session.scalar(stmt)

    async def create_user_with_default_settings(
        self,
        *,
        email: str,
        username: str,
        hashed_password: str,
        default_model: str = "gemma4:e2b",
    ) -> User:
        """Atomically create a ``User`` and its 1:1 default ``UserSettings`` row.

        Flushes both entities within the active transaction and refreshes the
        persisted ``User`` so server-generated timestamps are available immediately.
        """
        user = User(
            email=email.strip().lower(),
            username=username.strip(),
            hashed_password=hashed_password,
        )
        settings = UserSettings(
            user=user,
            default_model=default_model,
        )
        self._session.add_all([user, settings])
        await self._session.flush()
        await self._session.refresh(user)
        return user
