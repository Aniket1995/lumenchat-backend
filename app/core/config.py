"""Application configuration loaded from environment variables via pydantic-settings.

Enforces production security guards (such as rejecting insecure or short JWT
secrets outside development/test environments) and caches the active Settings
instance for dependency injection.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Annotated, Any

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEV_DEFAULT_JWT_SECRET = "dev-only-insecure-secret-change-in-prod"
_NON_PROD_ENVS = {"development", "test"}
_MIN_PROD_SECRET_LENGTH = 32


class Settings(BaseSettings):
    """Typed runtime settings aligned with ``backend/.env.example``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application
    APP_ENV: str = "development"
    APP_NAME: str = "ChatGPT Clone API"
    LOG_LEVEL: str = "INFO"

    # PostgreSQL & Redis
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5433/chatgpt_clone"
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_FALLBACK_MAXSIZE: int = 2048
    CACHE_FALLBACK_TTL_SECONDS: int = 3600

    # Auth & CORS
    JWT_SECRET_KEY: str = DEV_DEFAULT_JWT_SECRET
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    CORS_ORIGINS: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://localhost:3000",
    ]

    # LLM Provider ("ollama" or "mock")
    LLM_PROVIDER: str = "ollama"
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_DEFAULT_MODEL: str = "gemma4:e2b"
    OLLAMA_NUM_CTX: int = 4096
    OLLAMA_ENABLE_THINKING_DEFAULT: bool = False
    OLLAMA_TIMEOUT_SECONDS: int = 120
    MAX_HISTORY_MESSAGES: int = 16
    MAX_TOOL_ITERATIONS: int = 3

    # Rate Limiting
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_AUTH_REQUESTS: int = 20
    RATE_LIMIT_AUTH_WINDOW_SECONDS: int = 60
    RATE_LIMIT_CHAT_REQUESTS: int = 30
    RATE_LIMIT_CHAT_WINDOW_SECONDS: int = 60

    # Attachments & Multimodal Vision
    ATTACHMENT_STORAGE_DIR: str = "./uploads"
    MAX_ATTACHMENT_BYTES: int = 10 * 1024 * 1024
    MAX_ATTACHMENTS_PER_MESSAGE: int = 4
    MAX_PDF_STORED_CHARS: int = 40000
    MAX_PDF_CONTEXT_CHARS: int = 12000
    IMAGE_VISION_MAX_EDGE_PX: int = 1024
    MAX_VISION_HISTORY_TURNS: int = 2

    @field_validator("APP_ENV", mode="before")
    @classmethod
    def _normalize_app_env(cls, value: Any) -> str:
        """Normalize environment names to stripped lowercase strings."""
        if not isinstance(value, str):
            raise ValueError("APP_ENV must be a string")
        normalized = value.strip().lower()
        if not normalized:
            raise ValueError("APP_ENV must not be empty")
        return normalized

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> list[str]:
        """Support JSON arrays and comma-separated origin strings from env vars."""
        if isinstance(value, list):
            return [str(origin).strip() for origin in value if str(origin).strip()]
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith(("[", "{")):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError("CORS_ORIGINS JSON value must be a list of strings")
                return [str(origin).strip() for origin in parsed if str(origin).strip()]
            return [item.strip() for item in raw.split(",") if item.strip()]
        raise ValueError("CORS_ORIGINS must be a list of strings or comma-separated string")

    @model_validator(mode="after")
    def _validate_non_dev_security(self) -> Settings:
        """Fail fast if a non-development environment uses a weak or default JWT secret.

        WHY: Deploying with the well-known dev default or a short secret allows
        arbitrary JWT forgery across environments.
        """
        if self.APP_ENV not in _NON_PROD_ENVS:
            secret = self.JWT_SECRET_KEY.strip()
            if (
                not secret
                or secret == DEV_DEFAULT_JWT_SECRET
                or len(secret) < _MIN_PROD_SECRET_LENGTH
            ):
                raise ValueError(
                    "JWT_SECRET_KEY must be explicitly set to a strong secret "
                    f"(>= {_MIN_PROD_SECRET_LENGTH} chars, not the dev default) "
                    f"when APP_ENV={self.APP_ENV!r}"
                )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application Settings singleton."""
    return Settings()
