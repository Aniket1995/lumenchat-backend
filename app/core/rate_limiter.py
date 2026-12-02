"""Sliding-window rate limiter with Redis primary and in-memory fallback.

Uses Redis sorted sets (``ZREMRANGEBYSCORE`` + ``ZADD`` + ``ZCARD`` + ``ZRANGE`` +
``EXPIRE`` inside a ``MULTI/EXEC`` pipeline) to enforce exact sliding-window
quotas across workers while removing rejected members so blocked callers do not
consume slots. When Redis is unavailable or raises ``RedisError`` / ``OSError`` /
``TimeoutError``, degrades fail-open to an async-safe bounded in-memory
``deque`` window per key.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import redis.asyncio as aioredis
from fastapi import Request
from redis.exceptions import RedisError

from app.core.config import Settings

logger = logging.getLogger(__name__)

_REDIS_TIMEOUT_SECONDS = 1.0
_DEFAULT_KEY_PREFIX = "v1:ratelimit"
_DEFAULT_MAX_KEYS = 4096


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Outcome of a single sliding-window rate-limit evaluation."""

    allowed: bool
    limit: int
    remaining: int
    reset_at: int
    retry_after: int = 0

    def to_headers(self) -> dict[str, str]:
        """Return standard ``X-RateLimit-*`` response headers."""
        return {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(self.remaining),
            "X-RateLimit-Reset": str(self.reset_at),
        }

    def to_429_headers(self) -> dict[str, str]:
        """Return ``X-RateLimit-*`` headers plus ``Retry-After`` for HTTP 429."""
        headers = self.to_headers()
        headers["Retry-After"] = str(max(1, self.retry_after))
        return headers


def extract_client_ip(request: Request) -> str:
    """Extract the caller's IP address honoring proxy forwarding headers.

    Precedence:
    1. Leftmost non-empty entry in ``X-Forwarded-For``.
    2. Non-empty ``X-Real-IP``.
    3. ``request.client.host``.
    4. ``"unknown"`` fallback when no client address is available.
    """
    forwarded_for = request.headers.get("X-Forwarded-For")
    if forwarded_for:
        for candidate in forwarded_for.split(","):
            ip = candidate.strip()
            if ip:
                return ip

    real_ip = request.headers.get("X-Real-IP")
    if real_ip and real_ip.strip():
        return real_ip.strip()

    if request.client is not None and request.client.host:
        host = request.client.host.strip()
        if host:
            return host

    return "unknown"


class SlidingWindowRateLimiter:
    """Fail-open sliding-window rate limiter backed by Redis 7 and in-memory deques."""

    def __init__(
        self,
        *,
        redis_url: str | None = None,
        redis_client: Any | None = None,
        enabled: bool = True,
        key_prefix: str = _DEFAULT_KEY_PREFIX,
        max_keys: int = _DEFAULT_MAX_KEYS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        """Initialize the sliding-window rate limiter.

        Parameters
        ----------
        redis_url:
            Optional Redis connection string. Ignored when ``redis_client`` is provided.
        redis_client:
            Optional pre-built async Redis client (useful for unit tests/mocks).
        enabled:
            When ``False``, ``check()`` bypasses tracking and always allows requests.
        key_prefix:
            Namespace prefix prepended to all Redis and in-memory rate-limit keys.
        max_keys:
            Upper bound on distinct keys tracked simultaneously in the in-memory fallback.
        clock:
            Optional epoch clock returning float seconds (defaults to ``time.time``).
        """
        if max_keys <= 0:
            raise ValueError("max_keys must be a positive integer")

        self._enabled = enabled
        self._key_prefix = key_prefix.rstrip(":")
        self._max_keys = max_keys
        # WHY: Use epoch time (not monotonic) because X-RateLimit-Reset must be a
        # UTC epoch timestamp and Redis sorted-set scores are shared across workers.
        self._clock: Callable[[], float] = clock or time.time
        self._lock = asyncio.Lock()
        self._windows: OrderedDict[str, tuple[deque[float], int]] = OrderedDict()

        if redis_client is not None:
            self._redis: Any | None = redis_client
            self._owns_client = False
        elif redis_url:
            # WHY: Tight timeouts let a dead Redis server fail open to the in-memory
            # limiter immediately rather than blocking login or chat requests.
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
    def from_settings(cls, settings: Settings) -> SlidingWindowRateLimiter:
        """Construct a ``SlidingWindowRateLimiter`` from application ``Settings``."""
        return cls(
            redis_url=settings.REDIS_URL,
            enabled=settings.RATE_LIMIT_ENABLED,
        )

    @property
    def enabled(self) -> bool:
        """Return ``True`` when rate-limit enforcement is active."""
        return self._enabled

    def _build_key(self, key: str) -> str:
        """Format the namespaced rate-limit key."""
        return f"{self._key_prefix}:{key}" if self._key_prefix else key

    async def check(
        self,
        key: str,
        *,
        limit: int,
        window_seconds: int,
    ) -> RateLimitResult:
        """Evaluate and record one request against ``key``'s sliding window.

        Raises
        ------
        ValueError
            If ``limit`` or ``window_seconds`` is not positive.
        """
        if limit <= 0:
            raise ValueError("limit must be a positive integer")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be a positive integer")

        now = float(self._clock())
        if not self._enabled:
            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=limit,
                reset_at=int(math.ceil(now + window_seconds)),
                retry_after=0,
            )

        full_key = self._build_key(key)
        if self._redis is not None:
            try:
                return await self._check_redis(
                    full_key,
                    limit=limit,
                    window_seconds=window_seconds,
                    now=now,
                )
            except (RedisError, OSError, TimeoutError) as exc:
                logger.warning(
                    "Redis rate limiter failed for key=%s; failing open to memory: %s",
                    full_key,
                    exc,
                )

        return await self._check_memory(
            full_key,
            limit=limit,
            window_seconds=window_seconds,
            now=now,
        )

    async def _check_redis(
        self,
        full_key: str,
        *,
        limit: int,
        window_seconds: int,
        now: float,
    ) -> RateLimitResult:
        """Execute sliding-window tracking in a Redis sorted-set pipeline."""
        window_start = now - window_seconds
        member = f"{now:.6f}:{uuid.uuid4().hex}"
        ttl_seconds = max(1, int(math.ceil(window_seconds)) + 1)

        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.zremrangebyscore(full_key, "-inf", window_start)
            pipe.zadd(full_key, {member: now})
            pipe.zcard(full_key)
            pipe.zrange(full_key, 0, 0, withscores=True)
            pipe.expire(full_key, ttl_seconds)
            results = await pipe.execute()

        current_count = int(results[2])
        oldest_entries = results[3] or []
        oldest_ts = float(oldest_entries[0][1]) if oldest_entries else now
        reset_at = int(math.ceil(oldest_ts + window_seconds))

        if current_count > limit:
            # WHY: Remove the tentatively added member so repeated 429 requests do
            # not consume quota or extend the caller's lockout window.
            await self._redis.zrem(full_key, member)
            retry_after = max(1, int(math.ceil((oldest_ts + window_seconds) - now)))
            logger.warning(
                "Rate limit exceeded (redis) key=%s limit=%s retry_after=%ss",
                full_key,
                limit,
                retry_after,
            )
            return RateLimitResult(
                allowed=False,
                limit=limit,
                remaining=0,
                reset_at=reset_at,
                retry_after=retry_after,
            )

        remaining = max(0, limit - current_count)
        return RateLimitResult(
            allowed=True,
            limit=limit,
            remaining=remaining,
            reset_at=reset_at,
            retry_after=0,
        )

    async def _check_memory(
        self,
        full_key: str,
        *,
        limit: int,
        window_seconds: int,
        now: float,
    ) -> RateLimitResult:
        """Execute sliding-window tracking in the bounded in-memory ``deque`` store."""
        window_start = now - window_seconds
        async with self._lock:
            entry = self._windows.get(full_key)
            if entry is not None:
                dq, _prev_window = entry
                while dq and dq[0] <= window_start:
                    dq.popleft()
                self._windows[full_key] = (dq, window_seconds)
                self._windows.move_to_end(full_key)
            else:
                if len(self._windows) >= self._max_keys:
                    # WHY: Purge expired keys before LRU eviction so active clients
                    # are not evicted prematurely by stale one-off IP buckets.
                    expired_keys = [
                        k
                        for k, (k_dq, k_win) in self._windows.items()
                        if not k_dq or k_dq[-1] <= (now - k_win)
                    ]
                    for k in expired_keys:
                        self._windows.pop(k, None)
                    while len(self._windows) >= self._max_keys:
                        self._windows.popitem(last=False)

                dq = deque()
                self._windows[full_key] = (dq, window_seconds)

            if len(dq) >= limit:
                oldest_ts = dq[0]
                reset_at = int(math.ceil(oldest_ts + window_seconds))
                retry_after = max(1, int(math.ceil((oldest_ts + window_seconds) - now)))
                logger.warning(
                    "Rate limit exceeded (memory) key=%s limit=%s retry_after=%ss",
                    full_key,
                    limit,
                    retry_after,
                )
                return RateLimitResult(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    reset_at=reset_at,
                    retry_after=retry_after,
                )

            dq.append(now)
            oldest_ts = dq[0]
            reset_at = int(math.ceil(oldest_ts + window_seconds))
            remaining = max(0, limit - len(dq))
            return RateLimitResult(
                allowed=True,
                limit=limit,
                remaining=remaining,
                reset_at=reset_at,
                retry_after=0,
            )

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
                logger.warning("Redis rate limiter close failed: %s", exc)
