"""Unit tests for Argon2id password hashing, HS256 JWT lifecycle, and revocation store."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from app.core.config import Settings
from app.core.exceptions import UnauthorizedError
from app.core.security import (
    InMemoryTokenRevocationStore,
    TokenPayload,
    TokenRevocationStore,
    create_access_token,
    decode_access_token,
    get_token_revocation_store,
    hash_password,
    verify_password,
)


def _test_settings(*, expire_minutes: int = 60) -> Settings:
    """Create isolated Settings for JWT unit tests."""
    return Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="unit-test-secret-key-at-least-32-chars",
        JWT_ALGORITHM="HS256",
        ACCESS_TOKEN_EXPIRE_MINUTES=expire_minutes,
    )


class TestPasswordHashing:
    """Verify Argon2id password hashing and verification behavior."""

    def test_hash_and_verify_roundtrip(self) -> None:
        """Hashing produces an Argon2id digest that verifies only for the exact password."""
        hashed = hash_password("StrongPass123!")
        assert hashed.startswith("$argon2id$")
        assert hashed != "StrongPass123!"
        assert verify_password("StrongPass123!", hashed) is True
        assert verify_password("WrongPass123!", hashed) is False

    def test_verify_password_handles_empty_or_invalid_hash(self) -> None:
        """Malformed or empty hash strings return False rather than raising."""
        assert verify_password("StrongPass123!", "") is False
        assert verify_password("StrongPass123!", "not-a-valid-hash") is False


class TestJWTCreationAndDecoding:
    """Verify PyJWT HS256 token issuance, claim validation, and error mapping."""

    def test_create_and_decode_access_token_success(self) -> None:
        """Valid tokens decode into a ``TokenPayload`` with UUID ``sub`` and ``jti``."""
        settings = _test_settings(expire_minutes=30)
        user_id = uuid.uuid4()

        token, jti, expires_at = create_access_token(user_id, settings=settings)
        payload = decode_access_token(token, settings=settings)

        assert isinstance(payload, TokenPayload)
        assert payload.sub == user_id
        assert payload.jti == jti
        assert uuid.UUID(payload.jti)
        assert payload.exp == expires_at
        assert payload.exp - payload.iat == 30 * 60

    def test_decode_expired_token_raises_unauthorized(self) -> None:
        """Expired JWTs raise ``UnauthorizedError``."""
        settings = _test_settings()
        token, _jti, _exp = create_access_token(
            uuid.uuid4(),
            settings=settings,
            expires_delta=timedelta(seconds=-10),
        )

        with pytest.raises(UnauthorizedError, match="expired"):
            decode_access_token(token, settings=settings)

    def test_decode_tampered_signature_raises_unauthorized(self) -> None:
        """Tokens signed with a different secret or altered payload fail verification."""
        settings = _test_settings()
        other_settings = Settings(
            APP_ENV="test",
            JWT_SECRET_KEY="completely-different-secret-key-32-chars",
        )
        token, _jti, _exp = create_access_token(uuid.uuid4(), settings=other_settings)

        with pytest.raises(UnauthorizedError):
            decode_access_token(token, settings=settings)

        parts = token.split(".")
        tampered = f"{parts[0]}.{parts[1]}.invalid_signature"
        with pytest.raises(UnauthorizedError):
            decode_access_token(tampered, settings=settings)

    @pytest.mark.parametrize(
        "claims_override",
        [
            {"sub": None},
            {"sub": "not-a-uuid"},
            {"jti": ""},
            {"jti": None},
            {"exp": None},
            {"iat": None},
            {"exp": True},
            {"iat": "bad-iat"},
        ],
    )
    def test_decode_invalid_or_missing_required_claims_raises_unauthorized(
        self,
        claims_override: dict[str, object],
    ) -> None:
        """Tokens missing or corrupting ``sub``, ``jti``, ``exp``, or ``iat`` raise 401."""
        settings = _test_settings()
        now = int(datetime.now(UTC).timestamp())
        claims: dict[str, object] = {
            "sub": str(uuid.uuid4()),
            "jti": str(uuid.uuid4()),
            "iat": now,
            "exp": now + 300,
        }
        for key, value in claims_override.items():
            if value is None:
                claims.pop(key, None)
            else:
                claims[key] = value

        raw_token = jwt.encode(
            claims,
            settings.JWT_SECRET_KEY,
            algorithm=settings.JWT_ALGORITHM,
        )
        with pytest.raises(UnauthorizedError):
            decode_access_token(raw_token, settings=settings)


class TestInMemoryTokenRevocationStore:
    """Verify TTL expiry, capacity bounding, and lookup behavior."""

    async def test_revoke_and_expire_behavior(self) -> None:
        """Revoked ``jti`` returns True until ``now >= expires_at``, then expires."""
        clock = [1_000]
        store = InMemoryTokenRevocationStore(max_size=10, now_fn=lambda: clock[0])

        assert isinstance(store, TokenRevocationStore)
        await store.revoke("jti-1", expires_at=1_060)
        assert await store.is_revoked("jti-1") is True
        assert await store.is_revoked("unknown-jti") is False

        # Already-expired token is not retained
        await store.revoke("jti-past", expires_at=999)
        assert await store.is_revoked("jti-past") is False

        # Advance clock past expiration
        clock[0] = 1_060
        assert await store.is_revoked("jti-1") is False

    async def test_bounded_eviction_and_validation(self) -> None:
        """Store enforces ``max_size`` and rejects non-positive capacities."""
        with pytest.raises(ValueError):
            InMemoryTokenRevocationStore(max_size=0)

        clock = [100]
        store = InMemoryTokenRevocationStore(max_size=2, now_fn=lambda: clock[0])
        await store.revoke("jti-1", expires_at=200)
        await store.revoke("jti-2", expires_at=300)
        await store.revoke("jti-3", expires_at=400)

        # Expired entry is pruned before evicting active entries
        await store.revoke("jti-exp-1", expires_at=150)
        clock[0] = 160
        await store.revoke("jti-4", expires_at=500)
        assert await store.is_revoked("jti-2") is False
        assert await store.is_revoked("jti-3") is True
        assert await store.is_revoked("jti-4") is True

        # When no entries are expired, oldest active entry is evicted
        await store.revoke("jti-5", expires_at=600)
        assert await store.is_revoked("jti-3") is False
        assert await store.is_revoked("jti-4") is True
        assert await store.is_revoked("jti-5") is True

    def test_get_token_revocation_store_returns_protocol_instance(self) -> None:
        """Default dependency getter yields a ``TokenRevocationStore`` instance."""
        assert isinstance(get_token_revocation_store(), TokenRevocationStore)
