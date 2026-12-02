"""Structured JSON logging and HTTP request ID propagation middleware."""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger(__name__)
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")


def get_request_id() -> str:
    """Return the active request ID from context, or '-' outside a request."""
    return request_id_ctx.get()


class JsonFormatter(logging.Formatter):
    """Formats Python log records as single-line structured JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record into JSON including timestamp, level, logger, message, and id."""
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", None) or get_request_id(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(log_level: str = "INFO") -> None:
    """Configure root logging with the structured JSON formatter.

    Parameters
    ----------
    log_level:
        Logging threshold name (e.g. ``INFO``, ``DEBUG``, ``WARNING``).
    """
    level = getattr(logging, log_level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(level)

    # Align uvicorn loggers to emit the same structured JSON envelope.
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(logger_name)
        uv_logger.handlers.clear()
        uv_logger.propagate = True


def _extract_request_id(scope: Scope) -> str:
    """Return stripped ``X-Request-ID`` from ASGI scope headers, or a new UUIDv4."""
    for raw_name, raw_value in scope.get("headers", ()):
        if raw_name.lower() == b"x-request-id":
            incoming_id = raw_value.decode("latin-1").strip()
            if incoming_id:
                return incoming_id
            break
    return str(uuid.uuid4())


class RequestIDMiddleware:
    """Pure ASGI middleware propagating ``X-Request-ID`` across logs and HTTP responses.

    WHY: Starlette's ``BaseHTTPMiddleware`` wraps ``request._receive`` with
    ``receive_or_disconnect()``/``wrapped_receive()``, which pops and discards
    ``{"type": "http.disconnect"}`` before ``Request.is_disconnected()`` (running
    inside a pre-cancelled ``anyio.CancelScope``) reaches its checkpoint during
    SSE streaming. Keeping ``RequestIDMiddleware`` pure ASGI leaves ``receive``
    untouched so pre-token and mid-stream disconnects propagate immediately.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Initialize middleware wrapping ``app``."""
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Bind ``request_id`` into ContextVar + ``scope['state']`` and echo it on HTTP starts."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = _extract_request_id(scope)

        # WHY: Store on scope["state"] so outer ServerErrorMiddleware handlers can still
        # read request.state.request_id after ContextVar cleanup in the finally block.
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["request_id"] = request_id

        method = str(scope.get("method", ""))
        path = f"{scope.get('root_path', '')}{scope.get('path', '')}"
        token = request_id_ctx.set(request_id)
        started_at = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                # WHY: Inject X-Request-ID and emit the access log while
                # request_id_ctx is active so structured JSON logs retain request_id.
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Request-ID", request_id)
                duration_ms = (time.perf_counter() - started_at) * 1000.0
                logger.info(
                    "HTTP %s %s -> %s (duration_ms=%.2f)",
                    method,
                    path,
                    message.get("status", "-"),
                    duration_ms,
                )
            await send(message)

        try:
            # WHY: Pass the original ``receive`` untouched so SSE disconnect checks
            # observe ``http.disconnect`` directly from the ASGI server.
            await self.app(scope, receive, send_wrapper)
        except Exception:
            duration_ms = (time.perf_counter() - started_at) * 1000.0
            logger.warning(
                "HTTP %s %s -> unhandled exception (duration_ms=%.2f)",
                method,
                path,
                duration_ms,
            )
            raise
        finally:
            request_id_ctx.reset(token)
