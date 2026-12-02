"""Shared asynchronous transaction commit hook helpers for service boundaries."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

CommitCallback = Callable[[], Awaitable[None]]


async def maybe_commit(commit: CommitCallback | None) -> None:
    """Commit the active unit of work when a session commit hook is provided.

    WHY: FastAPI ``yield`` dependencies commit after HTTP response bytes leave
    the socket, which can race immediate follow-up reads or streams. Write
    services invoke this helper before invalidating caches or returning DTOs.
    """
    if commit is not None:
        await commit()
