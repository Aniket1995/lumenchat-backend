"""Unit tests for configuration, structured logging, exceptions, CORS, and error handlers."""

from __future__ import annotations

import json
import logging
import uuid

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.core.config import DEV_DEFAULT_JWT_SECRET, Settings, get_settings
from app.core.exceptions import (
    AppException,
    ConflictError,
    ForbiddenError,
    LLMProviderError,
    NotFoundError,
    RateLimitError,
    UnauthorizedError,
    ValidationError,
)
from app.core.logging import (
    JsonFormatter,
    RequestIDMiddleware,
    configure_logging,
    get_request_id,
)
from app.main import create_app


class _SamplePayload(BaseModel):
    count: int


def _build_test_app(settings: Settings | None = None) -> FastAPI:
    """Create a FastAPI app with test-only routes exercising every error handler."""
    active_settings = settings or Settings(
        APP_ENV="test",
        CORS_ORIGINS=["http://localhost:5173", "http://localhost:3000"],
    )
    test_app = create_app(active_settings)

    @test_app.get("/_test/log")
    async def _log_route() -> dict[str, str]:
        logging.getLogger("test.request").info("inside request handler")
        return {"request_id": get_request_id()}

    @test_app.get("/_test/app-error/{kind}")
    async def _app_error_route(kind: str) -> None:
        mapping: dict[str, AppException] = {
            "unauthorized": UnauthorizedError(),
            "forbidden": ForbiddenError(),
            "not_found": NotFoundError("Conversation missing"),
            "conflict": ConflictError("Email already exists"),
            "validation": ValidationError("Invalid temperature"),
            "rate_limit": RateLimitError(headers={"Retry-After": "30"}),
            "llm": LLMProviderError("Ollama timeout", code="LLM_TIMEOUT", status_code=504),
        }
        raise mapping[kind]

    @test_app.get("/_test/http-error")
    async def _http_error_route() -> None:
        raise HTTPException(status_code=403, detail="Explicit HTTP forbidden")

    @test_app.post("/_test/validate")
    async def _validate_route(payload: _SamplePayload) -> dict[str, int]:
        return {"count": payload.count}

    @test_app.get("/_test/unhandled")
    async def _unhandled_route() -> None:
        raise RuntimeError("Sensitive internal database string")

    return test_app


class TestSettingsConfig:
    """Verify environment loading, CORS_ORIGINS parsing, and JWT secret guards."""

    def test_defaults_when_env_not_set(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for var in (
            "APP_ENV",
            "ACCESS_TOKEN_EXPIRE_MINUTES",
            "OLLAMA_DEFAULT_MODEL",
            "OLLAMA_NUM_CTX",
            "OLLAMA_ENABLE_THINKING_DEFAULT",
            "MAX_HISTORY_MESSAGES",
            "MAX_TOOL_ITERATIONS",
            "CORS_ORIGINS",
        ):
            monkeypatch.delenv(var, raising=False)

        settings = Settings(_env_file=None)
        assert settings.APP_ENV == "development"
        assert settings.ACCESS_TOKEN_EXPIRE_MINUTES == 60
        assert settings.OLLAMA_DEFAULT_MODEL == "gemma4:e2b"
        assert settings.OLLAMA_NUM_CTX == 4096
        assert settings.OLLAMA_ENABLE_THINKING_DEFAULT is False
        assert settings.MAX_HISTORY_MESSAGES == 16
        assert settings.MAX_TOOL_ITERATIONS == 3
        assert settings.CORS_ORIGINS == ["http://localhost:5173", "http://localhost:3000"]

    def test_cors_origins_parses_json_and_csv(self) -> None:
        from_json = Settings(
            _env_file=None,
            CORS_ORIGINS='["https://app.example.com", "http://localhost:5173"]',
        )
        assert from_json.CORS_ORIGINS == ["https://app.example.com", "http://localhost:5173"]

        from_csv = Settings(
            _env_file=None,
            CORS_ORIGINS="https://a.example.com, https://b.example.com",
        )
        assert from_csv.CORS_ORIGINS == ["https://a.example.com", "https://b.example.com"]

        from_empty = Settings(_env_file=None, CORS_ORIGINS="   ")
        assert from_empty.CORS_ORIGINS == []

    def test_cors_origins_rejects_non_list_json(self) -> None:
        with pytest.raises(ValueError, match="list of strings"):
            Settings(_env_file=None, CORS_ORIGINS='{"origin": "http://localhost"}')

    def test_non_dev_rejects_default_and_short_jwt_secret(self) -> None:
        with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
            Settings(_env_file=None, APP_ENV="production", JWT_SECRET_KEY=DEV_DEFAULT_JWT_SECRET)

        with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
            Settings(_env_file=None, APP_ENV="staging", JWT_SECRET_KEY="too-short")

        with pytest.raises(ValueError, match="JWT_SECRET_KEY"):
            Settings(_env_file=None, APP_ENV="production", JWT_SECRET_KEY="   ")

    def test_non_dev_accepts_strong_jwt_secret_and_dev_test_allow_default(self) -> None:
        prod = Settings(
            _env_file=None,
            APP_ENV="PRODUCTION",
            JWT_SECRET_KEY="a-very-strong-production-secret-at-least-32-chars",
        )
        assert prod.APP_ENV == "production"

        dev = Settings(_env_file=None, APP_ENV="development")
        test = Settings(_env_file=None, APP_ENV="test")
        assert dev.JWT_SECRET_KEY == DEV_DEFAULT_JWT_SECRET
        assert test.JWT_SECRET_KEY == DEV_DEFAULT_JWT_SECRET

    def test_get_settings_is_cached(self) -> None:
        get_settings.cache_clear()
        first = get_settings()
        second = get_settings()
        assert first is second


class TestLoggingAndRequestID:
    """Verify structured JSON formatting and X-Request-ID middleware behavior."""

    def test_json_formatter_outputs_expected_fields_and_exception(self) -> None:
        formatter = JsonFormatter()
        try:
            raise ValueError("boom")
        except ValueError:
            import sys

            record = logging.LogRecord(
                name="app.test",
                level=logging.ERROR,
                pathname=__file__,
                lineno=10,
                msg="failure %s",
                args=("details",),
                exc_info=sys.exc_info(),
            )
        rendered = json.loads(formatter.format(record))
        assert rendered["level"] == "ERROR"
        assert rendered["logger"] == "app.test"
        assert rendered["message"] == "failure details"
        assert rendered["request_id"] == "-"
        assert "timestamp" in rendered
        assert "ValueError: boom" in rendered["exception"]

    async def test_request_id_echoed_and_generated_and_logged(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        configure_logging("INFO")
        app = _build_test_app()
        transport = httpx.ASGITransport(app=app)

        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            with caplog.at_level(logging.INFO, logger="test.request"):
                echoed = await client.get("/_test/log", headers={"X-Request-ID": "req-abc-123"})
                generated = await client.get("/_test/log")

        assert echoed.status_code == 200
        assert echoed.headers["X-Request-ID"] == "req-abc-123"
        assert echoed.json()["request_id"] == "req-abc-123"

        gen_id = generated.headers["X-Request-ID"]
        parsed_uuid = uuid.UUID(gen_id)
        assert str(parsed_uuid) == gen_id
        assert generated.json()["request_id"] == gen_id

        # ContextVar must be reset outside active request lifecycle.
        assert get_request_id() == "-"

    async def test_request_id_middleware_passthrough_unwrapped_receive_and_escape(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        seen_receives: list[object] = []

        async def _ws_app(scope: dict[str, object], receive: object, send: object) -> None:
            seen_receives.append(receive)

        async def _failing_http_app(
            scope: dict[str, object], receive: object, send: object
        ) -> None:
            seen_receives.append(receive)
            assert get_request_id() == "req-escape-1"
            raise RuntimeError("outer failure")

        async def _dummy_receive() -> dict[str, object]:
            return {"type": "http.disconnect"}

        async def _dummy_send(_message: dict[str, object]) -> None:
            return None

        ws_middleware = RequestIDMiddleware(_ws_app)
        ws_scope: dict[str, object] = {"type": "websocket", "path": "/ws"}
        await ws_middleware(ws_scope, _dummy_receive, _dummy_send)
        assert "state" not in ws_scope
        assert seen_receives[-1] is _dummy_receive

        http_middleware = RequestIDMiddleware(_failing_http_app)
        http_scope: dict[str, object] = {
            "type": "http",
            "method": "GET",
            "path": "/boom",
            "headers": [(b"X-Request-ID", b" req-escape-1 ")],
        }
        with caplog.at_level(logging.WARNING, logger="app.core.logging"):
            with pytest.raises(RuntimeError, match="outer failure"):
                await http_middleware(http_scope, _dummy_receive, _dummy_send)

        assert seen_receives[-1] is _dummy_receive
        assert http_scope["state"] == {"request_id": "req-escape-1"}
        assert get_request_id() == "-"
        assert any(
            "HTTP GET /boom -> unhandled exception" in rec.message
            for rec in caplog.records
        )


class TestGlobalExceptionHandlersAndCORS:
    """Verify uniform {detail, code, request_id} error responses and CORS headers."""

    @pytest.mark.parametrize(
        ("kind", "expected_status", "expected_code", "expected_detail"),
        [
            ("unauthorized", 401, "UNAUTHORIZED", "Authentication required"),
            ("forbidden", 403, "FORBIDDEN", "Permission denied"),
            ("not_found", 404, "NOT_FOUND", "Conversation missing"),
            ("conflict", 409, "CONFLICT", "Email already exists"),
            ("validation", 422, "VALIDATION_ERROR", "Invalid temperature"),
            ("rate_limit", 429, "RATE_LIMIT_EXCEEDED", "Rate limit exceeded"),
            ("llm", 504, "LLM_TIMEOUT", "Ollama timeout"),
        ],
    )
    async def test_app_exception_subclasses(
        self,
        kind: str,
        expected_status: int,
        expected_code: str,
        expected_detail: str,
    ) -> None:
        app = _build_test_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get(
                f"/_test/app-error/{kind}",
                headers={"X-Request-ID": f"req-{kind}"},
            )

        assert resp.status_code == expected_status
        assert resp.headers["X-Request-ID"] == f"req-{kind}"
        assert resp.json() == {
            "detail": expected_detail,
            "code": expected_code,
            "request_id": f"req-{kind}",
        }
        if kind == "rate_limit":
            assert resp.headers["Retry-After"] == "30"

    async def test_http_exception_and_missing_route(self) -> None:
        app = _build_test_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            explicit = await client.get("/_test/http-error", headers={"X-Request-ID": "req-http"})
            missing = await client.get("/does-not-exist", headers={"X-Request-ID": "req-404"})

        assert explicit.status_code == 403
        assert explicit.json() == {
            "detail": "Explicit HTTP forbidden",
            "code": "FORBIDDEN",
            "request_id": "req-http",
        }

        assert missing.status_code == 404
        assert missing.json() == {
            "detail": "Not Found",
            "code": "NOT_FOUND",
            "request_id": "req-404",
        }

    async def test_request_validation_error_returns_422_envelope(self) -> None:
        app = _build_test_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post(
                "/_test/validate",
                json={"count": "not-an-int"},
                headers={"X-Request-ID": "req-422"},
            )

        assert resp.status_code == 422
        body = resp.json()
        assert body["code"] == "VALIDATION_ERROR"
        assert body["request_id"] == "req-422"
        assert "body.count" in body["detail"]

    async def test_unhandled_exception_returns_500_without_leaking_details(self) -> None:
        app = _build_test_app()
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.get("/_test/unhandled", headers={"X-Request-ID": "req-500"})

        assert resp.status_code == 500
        assert resp.headers["X-Request-ID"] == "req-500"
        assert resp.json() == {
            "detail": "Internal server error",
            "code": "INTERNAL_SERVER_ERROR",
            "request_id": "req-500",
        }
        assert "Sensitive internal" not in resp.text

    async def test_cors_exposed_headers_and_health_live(self) -> None:
        app = _build_test_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            live = await client.get(
                "/health/live",
                headers={"Origin": "http://localhost:5173"},
            )
            disallowed = await client.get(
                "/health/live",
                headers={"Origin": "https://evil.example.com"},
            )

        assert live.status_code == 200
        assert live.json() == {"status": "ok"}
        assert live.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert live.headers["access-control-allow-credentials"] == "true"
        exposed = {
            h.strip()
            for h in live.headers["access-control-expose-headers"].split(",")
        }
        assert {
            "X-Request-ID",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-RateLimit-Reset",
            "Content-Disposition",
        }.issubset(exposed)

        assert "access-control-allow-origin" not in disallowed.headers
