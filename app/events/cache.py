"""Two-tier fail-open cache service (Redis 7 primary + bounded TTLCache fallback).

Provides JSON cache-aside helpers, prefix invalidation via non-blocking Redis
``SCAN``, health pings, and JWT ``jti`` revocation checks implementing the
``TokenRevocationStore`` protocol. Any Redis connectivity or timeout error logs
a warning and degrades gracefully to the async-safe in-memory ``TTLCache``
without raising to callers.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Callable
from typing import Any

import redis.asyncio as aioredis
from cachetools import TTLCache
from redis.exceptions import RedisError

from app.core.config import Settings

logger = logging.getLogger(__name__)

SETTINGS_CACHE_TTL_SECONDS = 300
CONVERSATIONS_LIST_CACHE_TTL_SECONDS = 120
MESSAGES_LIST_CACHE_TTL_SECONDS = 120

_REDIS_TIMEOUT_SECONDS = 1.0
_SCAN_BATCH_SIZE = 100


def settings_cache_key(user_id: uuid.UUID | str) -> str:
    """Return the canonical cache key for a user's settings."""
    return f"v1:settings:{user_id}"


def convs_default_cache_key(user_id: uuid.UUID | str) -> str:
    """Return the canonical cache key for a user's default conversation list page."""
    return f"v1:convs:{user_id}:default"


def conv_messages_cache_key(
    user_id: uuid.UUID | str,
    conversation_id: uuid.UUID | str,
) -> str:
    """Return the user-scoped cache key for a conversation's default message page."""
    return f"v1:conv:{user_id}:{conversation_id}:msgs"


def jwt_blacklist_key(jti: str) -> str:
    """Return the canonical blocklist key for a revoked JWT ``jti``."""
    return f"v1:jwt:blacklist:{jti}"


class CacheService:
    """Fail-open hybrid cache using ``redis.asyncio`` primary + ``TTLCache`` fallback.

    Satisfies ``TokenRevocationStore`` (``revoke`` / ``is_revoked``) so JWT logout
    blacklisting shares the same Redis + in-memory resilience guarantees.
    """

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        redis_client: Any | None = None,
        fallback_maxsize: int = 2048,
        fallback_ttl_seconds: int = 3600,
        clock: Callable[[], float] | None = None,
        wall_clock: Callable[[], int] | None = None,
    ) -> None:
        """Initialize ``CacheService`` with an optional Redis client/URL and TTLCache.

        Parameters
        ----------
        redis_url:
            Redis connection string. Ignored when ``redis_client`` is supplied.
        redis_client:
            Optional pre-built async Redis client (useful for unit tests/mocks).
        fallback_maxsize:
            Maximum number of entries retained in the in-memory fallback ``TTLCache``.
        fallback_ttl_seconds:
            Upper-bound TTL (seconds) for the underlying ``TTLCache`` container.
        clock:
            Optional monotonic clock returning float seconds (for deterministic tests).
        wall_clock:
            Optional UTC epoch clock returning integer seconds (for ``exp`` diffs).
        """
        if fallback_maxsize <= 0:
            raise ValueError("fallback_maxsize must be a positive integer")
        if fallback_ttl_seconds <= 0:
            raise ValueError("fallback_ttl_seconds must be a positive integer")

        self._clock: Callable[[], float] = clock or time.monotonic
        self._wall_clock: Callable[[], int] = wall_clock or (lambda: int(time.time()))
        # WHY: Store (expires_at_monotonic, raw_str) inside TTLCache so individual
        # keys enforce exact per-operation TTLs (e.g., 120s, 300s, or JWT remaining
        # lifetime) while TTLCache bounds total memory via LRU eviction.
        self._fallback: TTLCache[str, tuple[float, str]] = TTLCache(
            maxsize=fallback_maxsize,
            ttl=fallback_ttl_seconds,
            timer=self._clock,
        )
        self._lock = asyncio.Lock()

        if redis_client is not None:
            self._redis: Any | None = redis_client
            self._owns_client = False
        elif redis_url:
            # WHY: Tight connect/socket timeouts ensure a dead Redis node fails
            # fast into TTLCache instead of stalling API requests.
            self._redis = aioredis.from_url(
                redis_url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
                socket_timeout=_REDIS_TIMEOUT_SECONDS,
            )
            self._owns_client = True
        else:
            self._redis = None
            self._owns_client = False

    @classmethod
    def from_settings(cls, settings: Settings) -> CacheService:
        """Construct a ``CacheService`` configured from application ``Settings``."""
        # WHY: Ensure the in-memory TTLCache container outlives JWT access tokens
        # so fallback JWT revocations are never evicted before token expiry.
        effective_ttl = max(
            settings.CACHE_FALLBACK_TTL_SECONDS,
            settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        )
        return cls(
            redis_url=settings.REDIS_URL,
            fallback_maxsize=settings.CACHE_FALLBACK_MAXSIZE,
            fallback_ttl_seconds=effective_ttl,
        )

    @property
    def redis_client(self) -> Any | None:
        """Expose the underlying async Redis client (``None`` when memory-only)."""
        return self._redis

    async def _fallback_get(self, key: str) -> str | None:
        """Read ``key`` from the in-memory ``TTLCache`` if present and unexpired."""
        now = self._clock()
        async with self._lock:
            entry = self._fallback.get(key)
            if entry is None:
                return None
            expires_at, raw = entry
            if expires_at <= now:
                self._fallback.pop(key, None)
                return None
            return raw

    async def _fallback_set(self, key: str, raw: str, ttl_seconds: int) -> None:
        """Write ``key`` to the in-memory ``TTLCache`` with explicit expiration."""
        if ttl_seconds <= 0:
            await self._fallback_delete(key)
            return
        expires_at = self._clock() + ttl_seconds
        async with self._lock:
            self._fallback[key] = (expires_at, raw)

    async def _fallback_delete(self, key: str) -> None:
        """Remove ``key`` from the in-memory ``TTLCache`` if present."""
        async with self._lock:
            self._fallback.pop(key, None)

    async def _fallback_delete_prefix(self, prefix: str) -> int:
        """Delete all fallback keys starting with ``prefix`` and return count."""
        async with self._lock:
            matching = [key for key in list(self._fallback.keys()) if key.startswith(prefix)]
            for key in matching:
                self._fallback.pop(key, None)
            return len(matching)

    async def get_json(self, key: str) -> Any | None:
        """Fetch and JSON-decode ``key`` from Redis, falling back to ``TTLCache``.

        Returns ``None`` on cache miss or corrupted payload; never raises on Redis outage.
        """
        raw: str | None = None
        if self._redis is not None:
            try:
                redis_val = await self._redis.get(key)
                if redis_val is None:
                    return None
                raw = redis_val.decode("utf-8") if isinstance(redis_val, bytes) else str(redis_val)
                return json.loads(raw)
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning(
                    "Redis GET failed for key=%s; falling back to TTLCache: %s",
                    key,
                    exc,
                )
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                logger.warning("Corrupt JSON in Redis for key=%s; treating as miss: %s", key, exc)
                return None

        fallback_raw = await self._fallback_get(key)
        if fallback_raw is None:
            return None
        try:
            return json.loads(fallback_raw)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            logger.warning("Corrupt JSON in TTLCache for key=%s; treating as miss: %s", key, exc)
            return None

    async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
        """JSON-serialize and store ``value`` under ``key`` with ``ttl_seconds`` expiry."""
        if ttl_seconds <= 0:
            await self.delete(key)
            return

        raw = json.dumps(value, default=str)
        if self._redis is not None:
            try:
                await self._redis.set(key, raw, ex=ttl_seconds)
                return
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning(
                    "Redis SET failed for key=%s; falling back to TTLCache: %s",
                    key,
                    exc,
                )

        await self._fallback_set(key, raw, ttl_seconds)

    async def delete(self, key: str) -> None:
        """Invalidate ``key`` in both fallback ``TTLCache`` and Redis (fail-open)."""
        # WHY: Always evict local fallback too so a transient Redis outage or
        # recovery never serves stale cached entries from local memory.
        await self._fallback_delete(key)
        if self._redis is not None:
            try:
                await self._redis.delete(key)
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning("Redis DELETE failed for key=%s: %s", key, exc)

    async def delete_prefix(self, prefix: str) -> int:
        """Invalidate all keys starting with ``prefix`` across fallback and Redis ``SCAN``."""
        removed = await self._fallback_delete_prefix(prefix)
        if self._redis is not None:
            try:
                # WHY: Use non-blocking SCAN instead of KEYS * to avoid blocking
                # the single-threaded Redis event loop under production keyspaces.
                keys: list[str] = [
                    key
                    async for key in self._redis.scan_iter(
                        match=f"{prefix}*",
                        count=_SCAN_BATCH_SIZE,
                    )
                ]
                if keys:
                    deleted_count = await self._redis.delete(*keys)
                    removed = max(removed, int(deleted_count or 0))
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning("Redis delete_prefix failed for prefix=%s: %s", prefix, exc)
        return removed

    async def ping(self) -> bool:
        """Return ``True`` if Redis responds to ``PING``, else ``False`` (never raises)."""
        if self._redis is None:
            return False
        try:
            return bool(await self._redis.ping())
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Redis PING failed: %s", exc)
            return False

    async def is_redis_healthy(self) -> bool:
        """Alias for ``ping()`` indicating whether primary Redis is reachable."""
        return await self.ping()

    async def revoke_jti(self, jti: str, ttl_seconds: int) -> None:
        """Record ``jti`` in the JWT blocklist for ``ttl_seconds`` across tiers."""
        if ttl_seconds <= 0:
            return
        key = jwt_blacklist_key(jti)
        # WHY: Write JWT revocations to BOTH TTLCache and Redis so a subsequent
        # Redis outage (or recovery after an outage) never un-revokes a logged-out JWT.
        await self._fallback_set(key, "1", ttl_seconds)
        if self._redis is not None:
            try:
                await self._redis.set(key, "1", ex=ttl_seconds)
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning(
                    "Redis revoke_jti failed for jti=%s; retained in TTLCache: %s",
                    jti,
                    exc,
                )

    async def is_jti_revoked(self, jti: str) -> bool:
        """Return ``True`` if ``jti`` is blocklisted in Redis or fallback ``TTLCache``."""
        key = jwt_blacklist_key(jti)
        if self._redis is not None:
            try:
                if await self._redis.get(key) is not None:
                    return True
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning(
                    "Redis is_jti_revoked failed for jti=%s; checking TTLCache: %s",
                    jti,
                    exc,
                )
        # WHY: Also check local fallback when Redis returns None so tokens revoked
        # during a brief Redis outage remain blocked after Redis recovers.
        return (await self._fallback_get(key)) is not None

    async def revoke(self, jti: str, expires_at: int) -> None:
        """Implement ``TokenRevocationStore.revoke`` using remaining TTL ``exp - now``."""
        ttl_seconds = expires_at - self._wall_clock()
        if ttl_seconds > 0:
            await self.revoke_jti(jti, ttl_seconds)

    async def is_revoked(self, jti: str) -> bool:
        """Implement ``TokenRevocationStore.is_revoked``."""
        return await self.is_jti_revoked(jti)

    async def close(self) -> None:
        """Close the owned Redis connection pool gracefully without raising."""
        if self._redis is not None and self._owns_client:
            try:
                aclose = getattr(self._redis, "aclose", None)
                if callable(aclose):
                    await aclose()
                else:
                    await self._redis.close()
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning("Redis close failed: %s", exc)
