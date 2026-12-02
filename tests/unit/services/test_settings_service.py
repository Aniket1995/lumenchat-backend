"""Unit tests for ``SettingsUpdate``, ``SettingsRepository``, and ``SettingsService``."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.models.user import UserSettings
from app.repositories.settings_repository import SettingsRepository
from app.schemas.settings import SettingsOut, SettingsUpdate
from app.services.settings_service import SettingsService


def _make_app_settings(*, default_model: str = "gemma4:e2b") -> Settings:
    """Return isolated ``Settings`` for unit tests."""
    return Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="settings-unit-test-secret-key-32-chars",
        OLLAMA_DEFAULT_MODEL=default_model,
    )


def _make_user_settings(
    user_id: uuid.UUID,
    *,
    theme_mode: str = "dark",
    default_model: str = "gemma4:e2b",
    system_prompt: str | None = None,
    temperature: float = 0.7,
    stream_responses: bool = True,
    enable_thinking: bool = False,
) -> UserSettings:
    """Build an in-memory ``UserSettings`` ORM instance for mocked returns."""
    return UserSettings(
        id=uuid.uuid4(),
        user_id=user_id,
        theme_mode=theme_mode,
        default_model=default_model,
        system_prompt=system_prompt,
        temperature=temperature,
        stream_responses=stream_responses,
        enable_thinking=enable_thinking,
        updated_at=datetime.now(UTC),
    )


class TestSettingsSchemas:
    """Validation and boundary checks for ``SettingsUpdate`` and ``SettingsOut``."""

    @pytest.mark.parametrize("temperature", [0.0, 0.7, 2.0])
    def test_valid_temperature_boundaries(self, temperature: float) -> None:
        """Accepts temperatures inside the inclusive ``[0.0, 2.0]`` range."""
        payload = SettingsUpdate(temperature=temperature)
        assert payload.temperature == temperature
        assert payload.model_dump(exclude_unset=True) == {"temperature": temperature}

    @pytest.mark.parametrize("temperature", [-0.1, 2.1, float("nan"), float("inf"), True])
    def test_invalid_temperature_raises_validation_error(self, temperature: object) -> None:
        """Rejects out-of-range, non-finite, and boolean temperatures."""
        with pytest.raises(ValidationError):
            SettingsUpdate.model_validate({"temperature": temperature})

    def test_system_prompt_max_length_and_explicit_clear(self) -> None:
        """Allows 4000 chars, rejects 4001 chars, and distinguishes null from omitted."""
        max_prompt = "a" * 4000
        valid = SettingsUpdate(system_prompt=max_prompt)
        assert valid.system_prompt == max_prompt

        with pytest.raises(ValidationError):
            SettingsUpdate(system_prompt="a" * 4001)

        omitted = SettingsUpdate()
        assert omitted.model_dump(exclude_unset=True) == {}

        cleared = SettingsUpdate.model_validate({"system_prompt": None})
        assert "system_prompt" in cleared.model_fields_set
        assert cleared.model_dump(exclude_unset=True) == {"system_prompt": None}

    @pytest.mark.parametrize(
        "field",
        ["theme_mode", "default_model", "temperature", "stream_responses", "enable_thinking"],
    )
    def test_non_nullable_fields_reject_explicit_null(self, field: str) -> None:
        """Rejects explicit JSON ``null`` for non-nullable ``UserSettings`` columns."""
        with pytest.raises(ValidationError, match="cannot be null"):
            SettingsUpdate.model_validate({field: None})

    def test_theme_mode_and_default_model_validation(self) -> None:
        """Validates ``theme_mode`` literals and trims/bounds ``default_model``."""
        with pytest.raises(ValidationError):
            SettingsUpdate.model_validate({"theme_mode": "sepia"})

        trimmed = SettingsUpdate(default_model="  gemma4:e2b  ", theme_mode="light")
        assert trimmed.default_model == "gemma4:e2b"
        assert trimmed.theme_mode == "light"

        with pytest.raises(ValidationError):
            SettingsUpdate(default_model="   ")
        with pytest.raises(ValidationError):
            SettingsUpdate(default_model="m" * 121)


class TestSettingsService:
    """Unit tests for ``SettingsService`` business rules."""

    async def test_get_settings_returns_existing_without_creating(self) -> None:
        """Returns existing user settings directly when present."""
        user_id = uuid.uuid4()
        existing = _make_user_settings(
            user_id,
            theme_mode="light",
            system_prompt="Be concise.",
            temperature=0.3,
        )
        repo = AsyncMock()
        repo.get_by_user_id.return_value = existing

        service = SettingsService(repo, _make_app_settings())
        result = await service.get_settings(user_id)

        assert isinstance(result, SettingsOut)
        assert result.user_id == user_id
        assert result.theme_mode == "light"
        assert result.system_prompt == "Be concise."
        assert result.temperature == 0.3
        repo.get_by_user_id.assert_awaited_once_with(user_id)
        repo.create_default_for_user.assert_not_called()

    async def test_get_settings_auto_creates_defaults_when_missing(self) -> None:
        """Auto-creates default ``UserSettings`` if missing for resilience."""
        user_id = uuid.uuid4()
        created = _make_user_settings(user_id, default_model="gemma4:e2b")
        repo = AsyncMock()
        repo.get_by_user_id.return_value = None
        repo.create_default_for_user.return_value = created

        service = SettingsService(repo, _make_app_settings(default_model="gemma4:e2b"))
        result = await service.get_settings(user_id)

        assert result.user_id == user_id
        assert result.default_model == "gemma4:e2b"
        assert result.theme_mode == "dark"
        assert result.temperature == 0.7
        repo.create_default_for_user.assert_awaited_once_with(
            user_id,
            default_model="gemma4:e2b",
        )

    async def test_update_settings_forwards_only_explicit_fields(self) -> None:
        """Partial update forwards only set fields and preserves untouched ones."""
        user_id = uuid.uuid4()
        updated_row = _make_user_settings(
            user_id,
            theme_mode="light",
            default_model="gemma4:e2b",
            system_prompt="Keep it brief",
            temperature=0.0,
            stream_responses=True,
            enable_thinking=True,
        )
        repo = AsyncMock()
        repo.upsert_for_user.return_value = updated_row

        service = SettingsService(repo, _make_app_settings())
        payload = SettingsUpdate(theme_mode="light", temperature=0.0, enable_thinking=True)
        result = await service.update_settings(user_id, payload)

        repo.upsert_for_user.assert_awaited_once_with(
            user_id,
            {"theme_mode": "light", "temperature": 0.0, "enable_thinking": True},
            default_model="gemma4:e2b",
        )
        assert result.theme_mode == "light"
        assert result.temperature == 0.0
        assert result.enable_thinking is True
        assert result.system_prompt == "Keep it brief"

    async def test_update_settings_allows_clearing_system_prompt_to_none(self) -> None:
        """Explicit ``system_prompt=None`` forwards ``{'system_prompt': None}``."""
        user_id = uuid.uuid4()
        cleared_row = _make_user_settings(user_id, system_prompt=None)
        repo = AsyncMock()
        repo.upsert_for_user.return_value = cleared_row

        service = SettingsService(repo, _make_app_settings())
        payload = SettingsUpdate.model_validate({"system_prompt": None})
        result = await service.update_settings(user_id, payload)

        repo.upsert_for_user.assert_awaited_once_with(
            user_id,
            {"system_prompt": None},
            default_model="gemma4:e2b",
        )
        assert result.system_prompt is None


class TestSettingsRepository:
    """Unit tests for ``SettingsRepository`` using a mocked ``AsyncSession``."""

    async def test_create_default_and_get_by_user_id(self) -> None:
        """``get_by_user_id`` queries by ``user_id`` and ``create_default_for_user`` flushes."""
        user_id = uuid.uuid4()
        session = MagicMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()
        expected = _make_user_settings(user_id)
        session.scalar = AsyncMock(return_value=expected)

        repo = SettingsRepository(session)
        fetched = await repo.get_by_user_id(user_id)
        assert fetched is expected
        session.scalar.assert_awaited_once()

        created = await repo.create_default_for_user(user_id, default_model="gemma4:e2b")
        assert created.user_id == user_id
        assert created.default_model == "gemma4:e2b"
        session.add.assert_called_once_with(created)
        session.flush.assert_awaited_once()
        session.refresh.assert_awaited_once_with(created)

    async def test_upsert_for_user_creates_updates_and_validates_fields(self) -> None:
        """``upsert_for_user`` creates missing rows, patches existing, and guards fields."""
        user_id = uuid.uuid4()
        session = MagicMock()
        session.add = MagicMock()
        session.flush = AsyncMock()
        session.refresh = AsyncMock()

        # Missing row -> insert with overrides
        session.scalar = AsyncMock(return_value=None)
        repo = SettingsRepository(session)
        created = await repo.upsert_for_user(
            user_id,
            {"default_model": "custom-model", "temperature": 1.5},
            default_model="gemma4:e2b",
        )
        assert created.user_id == user_id
        assert created.default_model == "custom-model"
        assert created.temperature == 1.5
        session.add.assert_called_once_with(created)

        # Existing row + empty updates -> no flush
        session.flush.reset_mock()
        session.refresh.reset_mock()
        existing = _make_user_settings(user_id, theme_mode="dark", system_prompt="hi")
        session.scalar = AsyncMock(return_value=existing)
        untouched = await repo.upsert_for_user(user_id, {})
        assert untouched is existing
        session.flush.assert_not_awaited()

        # Existing row + updates -> mutates only supplied attributes
        patched = await repo.upsert_for_user(
            user_id,
            {"theme_mode": "light", "system_prompt": None},
        )
        assert patched.theme_mode == "light"
        assert patched.system_prompt is None
        assert patched.temperature == 0.7
        session.flush.assert_awaited_once()
        session.refresh.assert_awaited_once_with(existing)

        # Unsupported field -> ValueError
        with pytest.raises(ValueError, match="Unsupported settings field"):
            await repo.upsert_for_user(user_id, {"user_id": uuid.uuid4()})
