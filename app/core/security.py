"""Password hashing, HS256 JWT token lifecycle, and token revocation storage.

Provides Argon2id password hashing via ``pwdlib[argon2]``, PyJWT token creation
and validation with unique ``jti`` identifiers, and a ``TokenRevocationStore``
protocol with an async-safe bounded in-memory implementation (later swapped or
backed by Redis ``CacheService`` in Phase B4 without changing callers).
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

import jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError

from app.core.config import Settings, get_settings
from app.core.exceptions import UnauthorizedError

# WHY: PasswordHash.recommended() selects Argon2id with safe OWASP parameters,
# matching the hashing algorithm used by app/db/seed.py.
_PASSWORD_HASHER = PasswordHash.recommended()


@dataclass(frozen=True, slots=True)
class TokenPayload:
    """Validated claims extracted from an application access JWT."""

    sub: uuid.UUID
    jti: str
    exp: int
    iat: int


@runtime_checkable
class TokenRevocationStore(Protocol):
    """Protocol for recording and querying revoked JWT ``jti`` identifiers."""

    async def revoke(self, jti: str, expires_at: int) -> None:
        """Record ``jti`` as revoked until UTC epoch ``expires_at`` seconds."""

    async def is_revoked(self, jti: str) -> bool:
        """Return ``True`` if ``jti`` is currently revoked and unexpired."""


class InMemoryTokenRevocationStore:
    """Async-safe, bounded in-memory TTL store for revoked JWT ``jti`` values.

    WHY: Provides working ``/auth/logout`` revocation immediately in Phase B1
    while keeping the interface identical for the Redis-backed ``CacheService``
    blocklist in Phase B4.
    """

    def __init__(
        self,
        *,
        max_size: int = 10_000,
        now_fn: Callable[[], int] | None = None,
    ) -> None:
        """Initialize the bounded revocation store.

        Parameters
        ----------
        max_size:
            Maximum number of active revoked ``jti`` entries retained in memory.
        now_fn:
            Optional clock function returning current UTC epoch seconds
            (primarily for deterministic unit testing).
        """
        if max_size <= 0:
            raise ValueError("max_size must be a positive integer")
        self._max_size = max_size
        self._now_fn: Callable[[], int] = now_fn or (lambda: int(time.time()))
        self._revoked: dict[str, int] = {}
        self._lock = asyncio.Lock()

    def _prune_expired(self, now: int) -> None:
        """Remove entries whose ``expires_at`` timestamp is at or before ``now``."""
        expired = [key for key, exp in self._revoked.items() if exp <= now]
        for key in expired:
            del self._revoked[key]

    async def revoke(self, jti: str, expires_at: int) -> None:
        """Store ``jti`` until ``expires_at`` unless the token has already expired."""
        now = self._now_fn()
        if expires_at <= now:
            return
        async with self._lock:
            if jti not in self._revoked and len(self._revoked) >= self._max_size:
                self._prune_expired(now)
            # WHY: Evict the oldest inserted entry if still at capacity so memory
            # remains strictly bounded even under sustained logout traffic.
            while jti not in self._revoked and len(self._revoked) >= self._max_size:
                oldest_key = next(iter(self._revoked))
                del self._revoked[oldest_key]
            self._revoked[jti] = expires_at

    async def is_revoked(self, jti: str) -> bool:
        """Return ``True`` if ``jti`` exists in the store and has not yet expired."""
        now = self._now_fn()
        async with self._lock:
            expires_at = self._revoked.get(jti)
            if expires_at is None:
                return False
            if expires_at <= now:
                del self._revoked[jti]
                return False
            return True


_default_revocation_store = InMemoryTokenRevocationStore()


def get_token_revocation_store() -> TokenRevocationStore:
    """Return the active ``TokenRevocationStore`` dependency instance."""
    return _default_revocation_store


def hash_password(plain_password: str) -> str:
    """Hash ``plain_password`` using Argon2id."""
    return _PASSWORD_HASHER.hash(plain_password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify ``plain_password`` against an Argon2id ``hashed_password``."""
    if not hashed_password:
        return False
    try:
        return _PASSWORD_HASHER.verify(plain_password, hashed_password)
    except (UnknownHashError, ValueError):
        return False


def create_access_token(
    user_id: uuid.UUID | str,
    settings: Settings | None = None,
    expires_delta: timedelta | None = None,
) -> tuple[str, str, int]:
    """Create a signed HS256 access JWT for ``user_id``.

    Returns
    -------
    tuple[str, str, int]
        ``(encoded_jwt, jti, expires_at_epoch_seconds)``.
    """
    active_settings = settings or get_settings()
    subject = str(uuid.UUID(str(user_id)))
    now = datetime.now(UTC)
    delta = (
        expires_delta
        if expires_delta is not None
        else timedelta(minutes=active_settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    )
    issued_at = int(now.timestamp())
    expires_at = int((now + delta).timestamp())
    jti = str(uuid.uuid4())

    payload = {
        "sub": subject,
        "jti": jti,
        "iat": issued_at,
        "exp": expires_at,
    }
    token = jwt.encode(
        payload,
        active_settings.JWT_SECRET_KEY,
        algorithm=active_settings.JWT_ALGORITHM,
    )
    return token, jti, expires_at


def decode_access_token(
    token: str,
    settings: Settings | None = None,
) -> TokenPayload:
    """Decode and validate an access JWT, returning a structured ``TokenPayload``.

    Raises
    ------
    UnauthorizedError
        If the token signature is invalid, expired, or missing valid ``sub`` / ``jti`` claims.
    """
    active_settings = settings or get_settings()
    try:
        raw_payload = jwt.decode(
            token,
            active_settings.JWT_SECRET_KEY,
            algorithms=[active_settings.JWT_ALGORITHM],
            options={"require": ["sub", "jti", "exp", "iat"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise UnauthorizedError("Token has expired") from exc
    except jwt.InvalidTokenError as exc:
        raise UnauthorizedError("Invalid authentication token") from exc

    sub_raw = raw_payload.get("sub")
    jti_raw = raw_payload.get("jti")
    exp_raw = raw_payload.get("exp")
    iat_raw = raw_payload.get("iat")

    if not isinstance(sub_raw, str) or not sub_raw.strip():
        raise UnauthorizedError("Invalid token subject")
    try:
        user_id = uuid.UUID(sub_raw)
    except ValueError as exc:
        raise UnauthorizedError("Invalid token subject") from exc

    if not isinstance(jti_raw, str) or not jti_raw.strip():
        raise UnauthorizedError("Invalid token identifier")
    if isinstance(exp_raw, bool) or not isinstance(exp_raw, int | float):
        raise UnauthorizedError("Invalid token expiration")
    if isinstance(iat_raw, bool) or not isinstance(iat_raw, int | float):
        raise UnauthorizedError("Invalid token issued-at claim")

    return TokenPayload(
        sub=user_id,
        jti=jti_raw,
        exp=int(exp_raw),
        iat=int(iat_raw),
    )
