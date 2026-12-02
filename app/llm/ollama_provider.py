"""Ollama HTTP streaming LLM provider tuned for local RTX 2060 inference.

Streams NDJSON responses from ``{OLLAMA_BASE_URL}/api/chat``, discovers
installed models via ``/api/tags``, applies a system-prompt-preserving sliding
context window, and maps transport failures to domain ``LLMProviderError``.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx

from app.core.config import Settings, get_settings
from app.core.exceptions import LLMProviderError
from app.llm.base import (
    BaseLLMProvider,
    LLMChunk,
    LLMMessage,
    LLMModelInfo,
    LLMToolCall,
)

logger = logging.getLogger(__name__)


def _parse_arguments_dict(raw: str) -> dict[str, Any]:
    """Best-effort conversion of stringified tool-call arguments for Ollama replay."""
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"raw": raw}


def _extract_ollama_error_detail(body: bytes, status_code: int) -> str:
    """Format a readable error message from an Ollama >= 400 HTTP response."""
    text = body.decode("utf-8", errors="replace").strip()
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and parsed.get("error"):
                return f"Ollama HTTP {status_code}: {parsed['error']}"
        except json.JSONDecodeError:
            pass
        return f"Ollama HTTP {status_code}: {text[:300]}"
    return f"Ollama HTTP {status_code}"


class OllamaProvider(BaseLLMProvider):
    """Async ``httpx`` client wrapper targeting Ollama's ``/api/chat`` and ``/api/tags``."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        default_model: str | None = None,
        num_ctx: int | None = None,
        timeout_seconds: float | None = None,
        max_history_messages: int | None = None,
        client: httpx.AsyncClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        """Initialize the provider with explicit overrides or ``Settings`` defaults.

        Parameters
        ----------
        base_url:
            Ollama server origin (defaults to ``settings.OLLAMA_BASE_URL``).
        default_model:
            Fallback model name reported when ``/api/tags`` is unreachable.
        num_ctx:
            Default context token budget (``4096`` for 6 GB RTX 2060 VRAM).
        timeout_seconds:
            Per-request HTTP read/connect timeout in seconds.
        max_history_messages:
            Maximum total messages retained by the sliding history window.
        client:
            Optional shared/mocked ``httpx.AsyncClient`` (caller retains lifecycle).
        settings:
            Optional ``Settings`` instance; falls back to ``get_settings()``.
        """
        active_settings = settings or get_settings()
        self._base_url = (base_url or active_settings.OLLAMA_BASE_URL).rstrip("/")
        self._default_model = default_model or active_settings.OLLAMA_DEFAULT_MODEL
        self._num_ctx = num_ctx if num_ctx is not None else active_settings.OLLAMA_NUM_CTX
        self._timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(active_settings.OLLAMA_TIMEOUT_SECONDS)
        )
        self._max_history_messages = (
            max_history_messages
            if max_history_messages is not None
            else active_settings.MAX_HISTORY_MESSAGES
        )
        self._client = client

    @property
    def provider_name(self) -> Literal["ollama", "mock"]:
        """Return ``"ollama"`` as the active provider identifier."""
        return "ollama"

    @asynccontextmanager
    async def _client_context(self) -> AsyncIterator[httpx.AsyncClient]:
        """Yield an injected ``AsyncClient`` or manage a scoped per-call client.

        WHY: Creating a scoped client when none is injected guarantees immediate
        socket/stream teardown if an SSE consumer disconnects mid-generation.
        """
        if self._client is not None:
            yield self._client
            return

        async with httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(self._timeout_seconds),
        ) as owned_client:
            yield owned_client

    def _apply_sliding_window(self, messages: Sequence[LLMMessage]) -> list[LLMMessage]:
        """Truncate history to ``max_history_messages`` while keeping system prompts.

        WHY: Preserving leading ``role == "system"`` messages ensures custom user
        instructions remain active even after long multi-turn conversations.
        """
        limit = max(0, self._max_history_messages)
        if limit == 0:
            return []
        if len(messages) <= limit:
            return list(messages)

        leading_system: list[LLMMessage] = []
        idx = 0
        while idx < len(messages) and messages[idx].role == "system":
            leading_system.append(messages[idx])
            idx += 1

        if len(leading_system) >= limit:
            return leading_system[:limit]

        remaining_slots = limit - len(leading_system)
        tail = list(messages[idx:])
        return [*leading_system, *tail[-remaining_slots:]]

    @staticmethod
    def _serialize_message(message: LLMMessage) -> dict[str, Any]:
        """Convert an ``LLMMessage`` into Ollama ``/api/chat`` JSON format."""
        payload: dict[str, Any] = {
            "role": message.role,
            "content": message.content,
        }
        if message.images:
            payload["images"] = list(message.images)
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": (
                            tc.arguments
                            if isinstance(tc.arguments, dict)
                            else _parse_arguments_dict(tc.arguments)
                        ),
                    },
                }
                for tc in message.tool_calls
            ]
        if message.name is not None:
            payload["name"] = message.name
        if message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id
        return payload

    @staticmethod
    def _parse_ndjson_line(raw_line: str, fallback_model: str) -> tuple[list[LLMChunk], bool]:
        """Parse one Ollama NDJSON response line into ``(chunks, is_done)``."""
        try:
            data = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise LLMProviderError(f"Malformed JSON chunk from Ollama: {exc}") from exc

        if not isinstance(data, dict):
            raise LLMProviderError("Unexpected non-object NDJSON chunk from Ollama")

        if data.get("error"):
            raise LLMProviderError(f"Ollama returned error: {data['error']}")

        chunks: list[LLMChunk] = []
        message = data.get("message")
        if isinstance(message, dict):
            thinking = message.get("thinking")
            if isinstance(thinking, str) and thinking:
                chunks.append(LLMChunk(kind="thinking", delta=thinking))

            content = message.get("content")
            if isinstance(content, str) and content:
                chunks.append(LLMChunk(kind="token", delta=content))

            raw_tool_calls = message.get("tool_calls")
            if isinstance(raw_tool_calls, list):
                for raw_tc in raw_tool_calls:
                    if not isinstance(raw_tc, dict):
                        continue
                    fn = raw_tc.get("function")
                    if not isinstance(fn, dict) or not fn.get("name"):
                        continue
                    # WHY: Ollama frequently omits `id` on emitted tool_calls;
                    # synthesize a unique ID so SSE tool_call/tool_result correlate.
                    tc_id = str(raw_tc.get("id") or f"call_{uuid.uuid4().hex[:12]}")
                    tc_args = fn.get("arguments", {})
                    if not isinstance(tc_args, (dict, str)):
                        tc_args = {}
                    chunks.append(
                        LLMChunk(
                            kind="tool_call",
                            tool_call=LLMToolCall(
                                id=tc_id,
                                name=str(fn["name"]),
                                arguments=tc_args,
                            ),
                        )
                    )

        is_done = bool(data.get("done") is True)
        if is_done:
            chunks.append(
                LLMChunk(
                    kind="done",
                    model=str(data.get("model") or fallback_model),
                    prompt_tokens=int(data.get("prompt_eval_count") or 0),
                    eval_tokens=int(data.get("eval_count") or 0),
                    finish_reason=(
                        str(data["done_reason"]) if data.get("done_reason") is not None else None
                    ),
                )
            )
        return chunks, is_done

    async def stream_chat(
        self,
        *,
        messages: Sequence[LLMMessage],
        model: str,
        temperature: float = 0.7,
        enable_thinking: bool = False,
        tools: Sequence[dict[str, Any]] | None = None,
        num_ctx: int | None = None,
    ) -> AsyncIterator[LLMChunk]:
        """Stream chat completion chunks from Ollama ``POST /api/chat``.

        Raises
        ------
        LLMProviderError
            On connection errors, timeouts, HTTP >= 400 responses, or invalid NDJSON.
        """
        windowed = self._apply_sliding_window(messages)
        if len(windowed) < len(messages):
            logger.info(
                "Applied Ollama sliding window original=%s kept=%s",
                len(messages),
                len(windowed),
            )
        effective_num_ctx = num_ctx if num_ctx is not None else self._num_ctx

        # WHY: On RTX 2060 (6 GB VRAM) with gemma4:e2b, explicitly setting
        # `think=false` unless requested keeps TTFT sub-second, and capping
        # `num_ctx=4096` avoids CPU/RAM KV-cache spillover.
        request_payload: dict[str, Any] = {
            "model": model,
            "messages": [self._serialize_message(m) for m in windowed],
            "stream": True,
            "think": bool(enable_thinking),
            "options": {
                "temperature": temperature,
                "num_ctx": effective_num_ctx,
            },
        }
        if tools:
            request_payload["tools"] = list(tools)
        logger.info(
            "Starting Ollama /api/chat stream model=%s think=%s num_ctx=%s msgs=%s tools=%s",
            model,
            bool(enable_thinking),
            effective_num_ctx,
            len(windowed),
            len(tools) if tools else 0,
        )

        done_emitted = False
        try:
            async with self._client_context() as client:
                async with client.stream("POST", "/api/chat", json=request_payload) as response:
                    if response.status_code >= 400:
                        error_body = await response.aread()
                        detail = _extract_ollama_error_detail(error_body, response.status_code)
                        logger.warning("Ollama /api/chat failed: %s", detail)
                        raise LLMProviderError(detail)

                    async for raw_line in response.aiter_lines():
                        if not raw_line.strip():
                            continue
                        parsed_chunks, is_done = self._parse_ndjson_line(raw_line, model)
                        for chunk in parsed_chunks:
                            yield chunk
                        if is_done:
                            done_emitted = True
                            break
        except LLMProviderError:
            raise
        except httpx.TimeoutException as exc:
            logger.warning("Ollama /api/chat timed out after %ss", self._timeout_seconds)
            raise LLMProviderError(
                f"Ollama request timed out after {self._timeout_seconds}s"
            ) from exc
        except httpx.RequestError as exc:
            logger.warning("Ollama /api/chat connection error base_url=%s: %s", self._base_url, exc)
            raise LLMProviderError(
                f"Unable to connect to Ollama at {self._base_url}: {exc}"
            ) from exc

        if not done_emitted:
            yield LLMChunk(kind="done", model=model, prompt_tokens=0, eval_tokens=0)

    async def list_models(self) -> list[LLMModelInfo]:
        """Discover installed Ollama models via ``GET /api/tags``.

        Returns a fallback entry for ``default_model`` with ``available=False``
        when Ollama is unreachable or returns a non-200/invalid payload so
        ``GET /api/v1/models`` degrades gracefully.
        """
        fallback = [LLMModelInfo(name=self._default_model, size_bytes=None, available=False)]
        try:
            async with self._client_context() as client:
                response = await client.get("/api/tags")
            if response.status_code != 200:
                logger.warning(
                    "Ollama /api/tags returned HTTP %s; using unavailable fallback",
                    response.status_code,
                )
                return fallback

            payload = response.json()
            raw_models = payload.get("models") if isinstance(payload, dict) else None
            if not isinstance(raw_models, list):
                logger.warning("Unexpected Ollama /api/tags schema; using unavailable fallback")
                return fallback

            discovered: list[LLMModelInfo] = []
            for entry in raw_models:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name") or entry.get("model")
                if not name:
                    continue
                raw_size = entry.get("size")
                size_bytes = int(raw_size) if isinstance(raw_size, (int, float)) else None
                discovered.append(
                    LLMModelInfo(
                        name=str(name),
                        size_bytes=size_bytes,
                        available=True,
                    )
                )
            return discovered
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Failed to query Ollama /api/tags: %s", exc)
            return fallback

    async def health_check(self) -> bool:
        """Return ``True`` if ``GET /api/tags`` responds with HTTP 200 and valid JSON."""
        try:
            async with self._client_context() as client:
                response = await client.get("/api/tags")
            if response.status_code != 200:
                return False
            payload = response.json()
            return isinstance(payload, dict) and isinstance(payload.get("models"), list)
        except (httpx.HTTPError, ValueError):
            return False
