"""Shared integration test fixtures for Redis rate-limit state isolation."""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest_asyncio
import redis.asyncio as aioredis
from redis.exceptions import RedisError

from app.core.config import get_settings


async def _clear_rate_limit_keys() -> None:
    """Delete ``v1:ratelimit:*`` keys in Redis so integration tests do not leak quota."""
    client = aioredis.from_url(
        get_settings().REDIS_URL,
        encoding="utf-8",
        decode_responses=True,
        socket_connect_timeout=0.5,
        socket_timeout=0.5,
    )
    try:
        keys = [key async for key in client.scan_iter(match="v1:ratelimit:*", count=100)]
        if keys:
            await client.delete(*keys)
    except (RedisError, OSError, TimeoutError):
        pass
    finally:
        await client.aclose()


@pytest_asyncio.fixture(autouse=True)
async def _isolate_redis_rate_limits() -> AsyncIterator[None]:
    """Ensure every integration test starts and ends with clean rate-limit buckets."""
    await _clear_rate_limit_keys()
    try:
        yield
    finally:
        await _clear_rate_limit_keys()
