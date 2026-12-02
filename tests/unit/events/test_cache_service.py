"""Unit tests for ``CacheService`` two-tier Redis + TTLCache behavior."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.core.config import Settings
from app.core.security import TokenRevocationStore
from app.events.cache import (
    CacheService,
    conv_messages_cache_key,
    convs_default_cache_key,
    jwt_blacklist_key,
    settings_cache_key,
)


class _FakeAsyncRedis:
    """Minimal async Redis test double supporting get/set/delete/scan_iter/ping/aclose."""

    def __init__(self) -> None:
        self.store: dict[str, tuple[str, int | None]] = {}
        self.closed = False
        self.fail_with: Exception | None = None

    def _maybe_raise(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    async def get(self, key: str) -> str | None:
        self._maybe_raise()
        entry = self.store.get(key)
        return entry[0] if entry is not None else None

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self._maybe_raise()
        self.store[key] = (value, ex)
        return True

    async def delete(self, *keys: str) -> int:
        self._maybe_raise()
        removed = 0
        for key in keys:
            if key in self.store:
                del self.store[key]
                removed += 1
        return removed

    async def scan_iter(self, match: str = "*", count: int = 100) -> AsyncIterator[str]:
        self._maybe_raise()
        prefix = match[:-1] if match.endswith("*") else match
        for key in list(self.store.keys()):
            if key.startswith(prefix):
                yield key

    async def ping(self) -> bool:
        self._maybe_raise()
        return True

    async def aclose(self) -> None:
        self._maybe_raise()
        self.closed = True


class TestCacheKeyHelpersAndInit:
    """Verify canonical key formatters and constructor validation."""

    def test_key_builders_match_contract(self) -> None:
        uid = uuid.uuid4()
        cid = uuid.uuid4()
        assert settings_cache_key(uid) == f"v1:settings:{uid}"
        assert convs_default_cache_key(uid) == f"v1:convs:{uid}:default"
        assert conv_messages_cache_key(uid, cid) == f"v1:conv:{uid}:{cid}:msgs"
        assert jwt_blacklist_key("abc-123") == "v1:jwt:blacklist:abc-123"

    def test_constructor_validation_and_from_settings(self) -> None:
        with pytest.raises(ValueError, match="fallback_maxsize"):
            CacheService(fallback_maxsize=0)
        with pytest.raises(ValueError, match="fallback_ttl_seconds"):
            CacheService(fallback_ttl_seconds=0)

        settings = Settings(
            APP_ENV="test",
            REDIS_URL="redis://localhost:6379/0",
            CACHE_FALLBACK_MAXSIZE=512,
            CACHE_FALLBACK_TTL_SECONDS=600,
        )
        service = CacheService.from_settings(settings)
        assert isinstance(service, TokenRevocationStore)


class TestCacheServiceRedisPrimary:
    """Verify Redis primary hit/miss, set, delete, SCAN prefix invalidation, and ping."""

    async def test_redis_hit_miss_set_delete_and_prefix(self) -> None:
        redis = _FakeAsyncRedis()
        cache = CacheService(redis_client=redis)

        assert await cache.is_redis_healthy() is True
        assert await cache.get_json("missing") is None

        await cache.set_json("v1:user:1:a", {"x": 1}, ttl_seconds=60)
        await cache.set_json("v1:user:1:b", {"x": 2}, ttl_seconds=60)
        await cache.set_json("v1:user:2:a", {"x": 3}, ttl_seconds=60)

        assert await cache.get_json("v1:user:1:a") == {"x": 1}
        assert redis.store["v1:user:1:a"][1] == 60

        await cache.delete("v1:user:1:a")
        assert await cache.get_json("v1:user:1:a") is None
        assert await cache.get_json("v1:user:1:b") == {"x": 2}

        removed = await cache.delete_prefix("v1:user:1:")
        assert removed == 1
        assert await cache.get_json("v1:user:1:b") is None
        assert await cache.get_json("v1:user:2:a") == {"x": 3}

    async def test_corrupt_json_and_non_positive_ttl_are_handled_safely(self) -> None:
        redis = _FakeAsyncRedis()
        cache = CacheService(redis_client=redis)

        redis.store["bad"] = ("{not-valid-json", 60)
        assert await cache.get_json("bad") is None

        await cache.set_json("v1:tmp", {"a": 1}, ttl_seconds=60)
        await cache.set_json("v1:tmp", {"a": 2}, ttl_seconds=0)
        assert await cache.get_json("v1:tmp") is None


class TestCacheServiceFailOpenFallback:
    """Verify automatic TTLCache fallback on Redis outages without raising."""

    async def test_redis_outage_falls_back_to_ttl_cache_without_raising(self) -> None:
        redis = _FakeAsyncRedis()
        redis.fail_with = RedisConnectionError("Connection refused")
        now = [100.0]
        cache = CacheService(
            redis_client=redis,
            fallback_maxsize=10,
            fallback_ttl_seconds=300,
            clock=lambda: now[0],
        )

        assert await cache.ping() is False
        assert await cache.is_redis_healthy() is False

        await cache.set_json("v1:settings:u1", {"theme": "dark"}, ttl_seconds=30)
        assert await cache.get_json("v1:settings:u1") == {"theme": "dark"}

        await cache.set_json("v1:settings:u2", {"theme": "light"}, ttl_seconds=30)
        await cache.delete("v1:settings:u1")
        assert await cache.get_json("v1:settings:u1") is None
        assert await cache.get_json("v1:settings:u2") == {"theme": "light"}

        removed = await cache.delete_prefix("v1:settings:")
        assert removed == 1
        assert await cache.get_json("v1:settings:u2") is None

    async def test_fallback_ttl_expiry_and_maxsize_eviction(self) -> None:
        now = [1000.0]
        cache = CacheService(
            redis_url=None,
            fallback_maxsize=2,
            fallback_ttl_seconds=300,
            clock=lambda: now[0],
        )
        assert await cache.ping() is False

        await cache.set_json("k1", {"v": 1}, ttl_seconds=10)
        await cache.set_json("k2", {"v": 2}, ttl_seconds=50)
        assert await cache.get_json("k1") == {"v": 1}
        assert await cache.get_json("k2") == {"v": 2}

        # Touch k1 so k2 is LRU, then insert k3 -> k2 evicted due to maxsize=2
        await cache.get_json("k1")
        await cache.set_json("k3", {"v": 3}, ttl_seconds=50)
        assert await cache.get_json("k2") is None
        assert await cache.get_json("k1") == {"v": 1}
        assert await cache.get_json("k3") == {"v": 3}

        # Advance clock past k1's 10s TTL (k3 remains valid at 50s)
        now[0] = 1011.0
        assert await cache.get_json("k1") is None
        assert await cache.get_json("k3") == {"v": 3}

    async def test_corrupt_fallback_json_returns_none(self) -> None:
        now = [10.0]
        cache = CacheService(redis_url=None, clock=lambda: now[0])
        await cache._fallback_set("corrupt", "{bad", 60)
        assert await cache.get_json("corrupt") is None

    async def test_close_owned_redis_handles_errors_gracefully(self) -> None:
        mock_redis = MagicMock()
        mock_redis.aclose = AsyncMock(side_effect=RedisTimeoutError("timeout"))
        cache = CacheService(redis_client=mock_redis)
        cache._owns_client = True
        await cache.close()
        mock_redis.aclose.assert_awaited_once()

        # Legacy close() fallback branch
        legacy_redis = MagicMock(spec=["close"])
        legacy_redis.close = AsyncMock()
        legacy_cache = CacheService(redis_client=legacy_redis)
        legacy_cache._owns_client = True
        await legacy_cache.close()
        legacy_redis.close.assert_awaited_once()


class TestCacheServiceJWTRevocation:
    """Verify JWT ``jti`` blocklist across Redis and TTLCache fallback tiers."""

    async def test_jti_revocation_survives_redis_outage_and_recovery(self) -> None:
        redis = _FakeAsyncRedis()
        mono = [10.0]
        wall = [1_700_000_000]
        cache = CacheService(
            redis_client=redis,
            clock=lambda: mono[0],
            wall_clock=lambda: wall[0],
        )

        # Already expired token -> not stored
        await cache.revoke("jti-expired", expires_at=1_700_000_000)
        assert await cache.is_revoked("jti-expired") is False

        # Revoke while Redis is healthy -> present in both Redis and TTLCache
        await cache.revoke("jti-healthy", expires_at=1_700_000_060)
        assert jwt_blacklist_key("jti-healthy") in redis.store
        assert await cache.is_revoked("jti-healthy") is True

        # Redis goes down -> jti-healthy STILL blocked via TTLCache, and new logout works
        redis.fail_with = RedisConnectionError("Redis down")
        assert await cache.is_jti_revoked("jti-healthy") is True

        await cache.revoke("jti-during-outage", expires_at=1_700_000_030)
        assert await cache.is_jti_revoked("jti-during-outage") is True

        # Redis recovers (empty Redis) -> jti-during-outage STILL blocked via TTLCache
        redis.fail_with = None
        redis.store.clear()
        assert await cache.is_jti_revoked("jti-during-outage") is True

        # Advance clock past 30s TTL -> jti-during-outage expires cleanly
        mono[0] = 45.0
        assert await cache.is_jti_revoked("jti-during-outage") is False
