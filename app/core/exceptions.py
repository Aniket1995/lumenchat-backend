"""Domain exception hierarchy mapped to uniform HTTP error responses."""

from __future__ import annotations


class AppException(Exception):
    """Base application exception normalized into ``{detail, code, request_id}``."""

    default_detail: str = "Application error"
    default_code: str = "APP_ERROR"
    default_status_code: int = 400

    def __init__(
        self,
        detail: str | None = None,
        *,
        code: str | None = None,
        status_code: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        """Initialize an application error with HTTP status, machine code, and detail."""
        self.detail = detail if detail is not None else self.default_detail
        self.code = code if code is not None else self.default_code
        self.status_code = status_code if status_code is not None else self.default_status_code
        self.headers = headers
        super().__init__(self.detail)


class UnauthorizedError(AppException):
    """Raised when authentication credentials are missing, invalid, or revoked."""

    default_detail = "Authentication required"
    default_code = "UNAUTHORIZED"
    default_status_code = 401


class ForbiddenError(AppException):
    """Raised when an authenticated principal lacks permission for the operation."""

    default_detail = "Permission denied"
    default_code = "FORBIDDEN"
    default_status_code = 403


class NotFoundError(AppException):
    """Raised when a requested resource does not exist or is not owned by the caller."""

    default_detail = "Resource not found"
    default_code = "NOT_FOUND"
    default_status_code = 404


class ConflictError(AppException):
    """Raised when a state or uniqueness conflict prevents completing an operation."""

    default_detail = "Resource conflict"
    default_code = "CONFLICT"
    default_status_code = 409


class ValidationError(AppException):
    """Raised when domain-level validation fails outside Pydantic schema parsing."""

    default_detail = "Validation error"
    default_code = "VALIDATION_ERROR"
    default_status_code = 422


class RateLimitError(AppException):
    """Raised when a client exceeds the configured sliding-window rate limit."""

    default_detail = "Rate limit exceeded"
    default_code = "RATE_LIMIT_EXCEEDED"
    default_status_code = 429


class LLMProviderError(AppException):
    """Raised when the upstream LLM provider fails, times out, or returns invalid output."""

    default_detail = "LLM provider error"
    default_code = "LLM_PROVIDER_ERROR"
    default_status_code = 502
