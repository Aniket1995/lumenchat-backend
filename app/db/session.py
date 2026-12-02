"""Async SQLAlchemy engine, session factory, and FastAPI DB dependency."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Return the lazily initialized singleton ``AsyncEngine``.

    WHY: Lazy initialization avoids opening database pools at import time so
    pure unit tests and CLI tools can import models without a live Postgres server.
    """
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.DATABASE_URL,
            echo=False,
            pool_pre_ping=True,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the lazily initialized ``async_sessionmaker`` bound to the engine."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return _session_factory


async def dispose_engine() -> None:
    """Dispose the active ``AsyncEngine`` pool and reset cached session state."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
    _session_factory = None


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """Yield a request-scoped ``AsyncSession`` with automatic commit/rollback.

    Yields
    ------
    AsyncSession
        Active asynchronous SQLAlchemy session. Commits on clean completion and
        rolls back if an unhandled exception escapes the request handler.
    """
    session_factory = get_session_factory()
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def ping_database(
    session: AsyncSession,
    *,
    timeout_seconds: float = 2.0,
) -> bool:
    """Execute a bounded ``SELECT 1`` health probe against PostgreSQL."""
    try:
        # WHY: Bound probe latency so readiness endpoints fail fast for orchestrators.
        await asyncio.wait_for(
            session.execute(text("SELECT 1")),
            timeout=timeout_seconds,
        )
        return True
    except Exception as exc:
        logger.warning("PostgreSQL readiness check failed (%s): %s", type(exc).__name__, exc)
        # WHY: Cleanly roll back any failed/aborted transaction state so
        # get_db_session's post-yield commit() does not raise on teardown.
        try:
            await session.rollback()
        except Exception:
            pass
        return False
