"""Unit tests for ``SlidingWindowRateLimiter``, ``RateLimitResult``, and IP parsing."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest
from fastapi import Request
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.config import Settings
from app.core.rate_limiter import (
    RateLimitResult,
    SlidingWindowRateLimiter,
    extract_client_ip,
)


class _MutableClock:
    """Deterministic manual epoch clock for sliding-window expiry tests."""

    def __init__(self, initial: float = 1_700_000_000.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> float:
        self.now += seconds
        return self.now


class _FakePipeline:
    """Minimal async Redis pipeline implementing sorted-set sliding-window ops."""

    def __init__(self, redis: _FakeRedisSortedSet) -> None:
        self._redis = redis
        self._ops: list[tuple[str, tuple[Any, ...]]] = []

    async def __aenter__(self) -> _FakePipeline:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._ops.clear()

    def zremrangebyscore(self, key: str, min_score: str | float, max_score: float) -> None:
        self._ops.append(("zremrangebyscore", (key, min_score, max_score)))

    def zadd(self, key: str, mapping: dict[str, float]) -> None:
        self._ops.append(("zadd", (key, mapping)))

    def zcard(self, key: str) -> None:
        self._ops.append(("zcard", (key,)))

    def zrange(self, key: str, start: int, stop: int, *, withscores: bool = False) -> None:
        self._ops.append(("zrange", (key, start, stop, withscores)))

    def expire(self, key: str, ttl: int) -> None:
        self._ops.append(("expire", (key, ttl)))

    async def execute(self) -> list[Any]:
        if self._redis.fail_with is not None:
            raise self._redis.fail_with

        results: list[Any] = []
        for op_name, args in self._ops:
            if op_name == "zremrangebyscore":
                key, _min_s, max_s = args
                zset = self._redis.zsets.setdefault(key, {})
                to_del = [m for m, score in zset.items() if score <= float(max_s)]
                for m in to_del:
                    del zset[m]
                results.append(len(to_del))
            elif op_name == "zadd":
                key, mapping = args
                zset = self._redis.zsets.setdefault(key, {})
                added = 0
                for member, score in mapping.items():
                    if member not in zset:
                        added += 1
                    zset[member] = float(score)
                results.append(added)
            elif op_name == "zcard":
                (key,) = args
                results.append(len(self._redis.zsets.get(key, {})))
            elif op_name == "zrange":
                key, start, stop, withscores = args
                items = sorted(
                    self._redis.zsets.get(key, {}).items(),
                    key=lambda kv: kv[1],
                )
                end = None if stop == -1 else stop + 1
                sliced = items[start:end]
                results.append(sliced if withscores else [m for m, _ in sliced])
            elif op_name == "expire":
                key, ttl = args
                self._redis.ttls[key] = ttl
                results.append(True)
        return results


class _FakeRedisSortedSet:
    """In-memory async Redis test double supporting sorted-set rate-limiting."""

    def __init__(self) -> None:
        self.zsets: dict[str, dict[str, float]] = {}
        self.ttls: dict[str, int] = {}
        self.fail_with: Exception | None = None
        self.closed = False

    def pipeline(self, *, transaction: bool = True) -> _FakePipeline:
        del transaction
        return _FakePipeline(self)

    async def zrem(self, key: str, *members: str) -> int:
        if self.fail_with is not None:
            raise self.fail_with
        zset = self.zsets.get(key, {})
        removed = 0
        for member in members:
            if member in zset:
                del zset[member]
                removed += 1
        return removed

    async def aclose(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with
        self.closed = True


def _make_request(
    *,
    headers: Iterable[tuple[str, str]] = (),
    client_host: str | None = "10.1.2.3",
) -> Request:
    """Construct a minimal Starlette ``Request`` for IP extraction tests."""
    scope: dict[str, Any] = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/auth/login",
        "headers": [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers],
        "client": (client_host, 12345) if client_host is not None else None,
    }
    return Request(scope)


class TestExtractClientIP:
    """Verify proxy-header precedence and fallbacks for client IP extraction."""

    def test_x_forwarded_for_single_and_multiple_and_blank_entries(self) -> None:
        single = _make_request(headers=[("X-Forwarded-For", "203.0.113.10")])
        assert extract_client_ip(single) == "203.0.113.10"

        multi = _make_request(
            headers=[("X-Forwarded-For", "198.51.100.7, 10.0.0.5, 172.16.0.1")],
            client_host="127.0.0.1",
        )
        assert extract_client_ip(multi) == "198.51.100.7"

        leading_blanks = _make_request(
            headers=[("X-Forwarded-For", " ,  , 198.51.100.9 , 10.0.0.5")],
        )
        assert extract_client_ip(leading_blanks) == "198.51.100.9"

    def test_x_real_ip_and_client_host_and_unknown_fallbacks(self) -> None:
        real_ip = _make_request(
            headers=[("X-Forwarded-For", " , "), ("X-Real-IP", " 203.0.113.42 ")],
            client_host="127.0.0.1",
        )
        assert extract_client_ip(real_ip) == "203.0.113.42"

        socket_only = _make_request(client_host="192.0.2.55")
        assert extract_client_ip(socket_only) == "192.0.2.55"

        unknown = _make_request(headers=[("X-Real-IP", "   ")], client_host=None)
        assert extract_client_ip(unknown) == "unknown"


class TestRateLimiterValidationAndHeaders:
    """Verify configuration validation, header formatting, and disabled bypass."""

    async def test_validation_guards(self) -> None:
        with pytest.raises(ValueError, match="max_keys"):
            SlidingWindowRateLimiter(max_keys=0)

        limiter = SlidingWindowRateLimiter()
        with pytest.raises(ValueError, match="limit"):
            await limiter.check("k", limit=0, window_seconds=60)
        with pytest.raises(ValueError, match="window_seconds"):
            await limiter.check("k", limit=5, window_seconds=0)

    def test_rate_limit_result_headers_and_from_settings(self) -> None:
        res = RateLimitResult(
            allowed=False,
            limit=20,
            remaining=0,
            reset_at=1_700_000_060,
            retry_after=15,
        )
        assert res.to_headers() == {
            "X-RateLimit-Limit": "20",
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": "1700000060",
        }
        assert res.to_429_headers() == {
            "X-RateLimit-Limit": "20",
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": "1700000060",
            "Retry-After": "15",
        }

        settings = Settings(
            _env_file=None,
            APP_ENV="test",
            REDIS_URL="redis://localhost:6379/0",
            RATE_LIMIT_ENABLED=False,
        )
        limiter = SlidingWindowRateLimiter.from_settings(settings)
        assert limiter.enabled is False

    async def test_rate_limit_disabled_bypasses_without_touching_redis(self) -> None:
        redis = _FakeRedisSortedSet()
        redis.fail_with = RedisConnectionError("Should not be called when disabled")
        clock = _MutableClock(1_700_000_000.0)
        limiter = SlidingWindowRateLimiter(
            redis_client=redis,
            enabled=False,
            clock=clock,
        )

        for _ in range(10):
            res = await limiter.check("auth:ip:1.2.3.4", limit=2, window_seconds=60)
            assert res.allowed is True
            assert res.limit == 2
            assert res.remaining == 2
            assert res.reset_at == 1_700_000_060
        assert redis.zsets == {}


class TestSlidingWindowRedisAndFallback:
    """Verify Redis sorted-set sliding window, expiry reset, and fail-open fallback."""

    async def test_redis_allowance_429_no_slot_leak_and_window_expiry(self) -> None:
        redis = _FakeRedisSortedSet()
        clock = _MutableClock(1_700_000_000.0)
        limiter = SlidingWindowRateLimiter(redis_client=redis, clock=clock)

        r1 = await limiter.check("user:u1", limit=3, window_seconds=60)
        assert r1.allowed is True
        assert r1.remaining == 2
        assert r1.reset_at == 1_700_000_060

        clock.advance(10.0)
        r2 = await limiter.check("user:u1", limit=3, window_seconds=60)
        assert r2.allowed is True
        assert r2.remaining == 1

        clock.advance(10.0)
        r3 = await limiter.check("user:u1", limit=3, window_seconds=60)
        assert r3.allowed is True
        assert r3.remaining == 0

        # 4th request at t+20 is rejected, does not consume a slot, and sets Retry-After=40
        r4 = await limiter.check("user:u1", limit=3, window_seconds=60)
        assert r4.allowed is False
        assert r4.remaining == 0
        assert r4.retry_after == 40
        assert r4.reset_at == 1_700_000_060
        assert len(redis.zsets["v1:ratelimit:user:u1"]) == 3
        assert redis.ttls["v1:ratelimit:user:u1"] == 61

        # Advance to t=60 -> first request (t=0) expires, opening exactly 1 slot
        clock.advance(40.0)
        r5 = await limiter.check("user:u1", limit=3, window_seconds=60)
        assert r5.allowed is True
        assert r5.remaining == 0
        assert r5.reset_at == 1_700_000_070

    async def test_redis_outage_fails_open_to_in_memory_limiter(self) -> None:
        redis = _FakeRedisSortedSet()
        redis.fail_with = RedisConnectionError("Simulated Redis outage")
        clock = _MutableClock(1_700_000_000.0)
        limiter = SlidingWindowRateLimiter(redis_client=redis, clock=clock)

        a1 = await limiter.check("auth:ip:203.0.113.1", limit=2, window_seconds=30)
        a2 = await limiter.check("auth:ip:203.0.113.1", limit=2, window_seconds=30)
        a3 = await limiter.check("auth:ip:203.0.113.1", limit=2, window_seconds=30)

        assert (a1.allowed, a1.remaining) == (True, 1)
        assert (a2.allowed, a2.remaining) == (True, 0)
        assert (a3.allowed, a3.remaining, a3.retry_after) == (False, 0, 30)

        # Window expiry in memory fallback
        clock.advance(30.0)
        a4 = await limiter.check("auth:ip:203.0.113.1", limit=2, window_seconds=30)
        assert a4.allowed is True
        assert a4.remaining == 1

    async def test_in_memory_bounded_key_eviction_and_close(self) -> None:
        clock = _MutableClock(1_700_000_000.0)
        limiter = SlidingWindowRateLimiter(max_keys=2, clock=clock)

        await limiter.check("k1", limit=2, window_seconds=10)
        clock.advance(5.0)
        await limiter.check("k2", limit=2, window_seconds=10)

        # Advance past k1's expiry, then add k3 -> k1 is purged before k2
        clock.advance(6.0)
        await limiter.check("k3", limit=2, window_seconds=10)
        assert "v1:ratelimit:k1" not in limiter._windows
        assert "v1:ratelimit:k2" in limiter._windows

        # Both k2 and k3 are active; adding k4 triggers LRU eviction of k2
        await limiter.check("k4", limit=2, window_seconds=10)
        assert len(limiter._windows) == 2
        assert "v1:ratelimit:k2" not in limiter._windows

        # Non-owned client close is a no-op; owned client close catches RedisError
        failing_redis = _FakeRedisSortedSet()
        failing_redis.fail_with = TimeoutError("close timeout")
        owned_limiter = SlidingWindowRateLimiter(redis_client=failing_redis)
        owned_limiter._owns_client = True
        await owned_limiter.close()
