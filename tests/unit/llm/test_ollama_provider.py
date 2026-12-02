"""Unit tests for ``OllamaProvider`` NDJSON streaming, windowing, and error handling."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from app.core.config import Settings
from app.core.dependencies import build_llm_provider
from app.core.exceptions import LLMProviderError
from app.llm.base import LLMChunk, LLMMessage, LLMModelInfo, LLMToolCall
from app.llm.mock_provider import MockLLMProvider
from app.llm.ollama_provider import OllamaProvider


class _FakeAsyncByteStream(httpx.AsyncByteStream):
    """Async byte stream yielding NDJSON lines and tracking closure."""

    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for line in self._lines:
            yield line

    async def aclose(self) -> None:
        self.closed = True


def _make_mock_client(
    handler: Any,
    *,
    base_url: str = "http://ollama.test:11434",
) -> httpx.AsyncClient:
    """Build an ``httpx.AsyncClient`` backed by a ``MockTransport``."""
    return httpx.AsyncClient(
        base_url=base_url,
        transport=httpx.MockTransport(handler),
    )


class TestOllamaProviderStreaming:
    """Tests for ``OllamaProvider.stream_chat`` payload, parsing, and errors."""

    async def test_stream_parses_thinking_tokens_tool_calls_and_done(self) -> None:
        """Parses thinking, content tokens, tool_calls (with & without ID), and done."""
        captured_payload: dict[str, Any] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_payload
            assert request.url.path == "/api/chat"
            captured_payload = json.loads(request.content.decode("utf-8"))
            ndjson_lines = [
                json.dumps(
                    {
                        "model": "gemma4:e2b",
                        "message": {"role": "assistant", "content": "", "thinking": "Step 1. "},
                        "done": False,
                    }
                ).encode("utf-8")
                + b"\n",
                b"\n",  # Blank line should be ignored gracefully.
                json.dumps(
                    {
                        "model": "gemma4:e2b",
                        "message": {"role": "assistant", "content": "Hello "},
                        "done": False,
                    }
                ).encode("utf-8")
                + b"\n",
                json.dumps(
                    {
                        "model": "gemma4:e2b",
                        "message": {
                            "role": "assistant",
                            "content": "world!",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "render_chart",
                                        "arguments": {"title": "Latency"},
                                    }
                                },
                                {
                                    "id": "call_explicit_99",
                                    "function": {
                                        "name": "present_choices",
                                        "arguments": '{"items": []}',
                                    },
                                },
                            ],
                        },
                        "done": False,
                    }
                ).encode("utf-8")
                + b"\n",
                json.dumps(
                    {
                        "model": "gemma4:e2b",
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": "stop",
                        "prompt_eval_count": 42,
                        "eval_count": 19,
                    }
                ).encode("utf-8")
                + b"\n",
            ]
            return httpx.Response(200, stream=_FakeAsyncByteStream(ndjson_lines))

        client = _make_mock_client(_handler)
        provider = OllamaProvider(
            base_url="http://ollama.test:11434",
            client=client,
        )
        chunks: list[LLMChunk] = []
        async with client:
            async for chunk in provider.stream_chat(
                messages=[LLMMessage(role="user", content="Hi")],
                model="gemma4:e2b",
                temperature=0.3,
                enable_thinking=True,
                tools=[{"type": "function", "function": {"name": "render_chart"}}],
                num_ctx=2048,
            ):
                chunks.append(chunk)

        assert captured_payload["think"] is True
        assert captured_payload["stream"] is True
        assert captured_payload["options"] == {"temperature": 0.3, "num_ctx": 2048}
        assert len(captured_payload["tools"]) == 1

        assert [c.kind for c in chunks] == [
            "thinking",
            "token",
            "token",
            "tool_call",
            "tool_call",
            "done",
        ]
        assert chunks[0].delta == "Step 1. "
        assert chunks[1].delta == "Hello "
        assert chunks[2].delta == "world!"
        assert chunks[3].tool_call is not None
        assert chunks[3].tool_call.id.startswith("call_")
        assert chunks[3].tool_call.name == "render_chart"
        assert chunks[3].tool_call.arguments == {"title": "Latency"}
        assert chunks[4].tool_call is not None
        assert chunks[4].tool_call.id == "call_explicit_99"
        assert chunks[4].tool_call.arguments == '{"items": []}'
        assert chunks[5].prompt_tokens == 42
        assert chunks[5].eval_tokens == 19
        assert chunks[5].finish_reason == "stop"

    async def test_default_think_false_and_rtx2060_num_ctx_4096(self) -> None:
        """Defaults to ``think=False`` and ``num_ctx=4096`` when not overridden."""
        captured_payload: dict[str, Any] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_payload
            captured_payload = json.loads(request.content.decode("utf-8"))
            line = json.dumps({"model": "gemma4:e2b", "done": True}).encode("utf-8") + b"\n"
            return httpx.Response(200, stream=_FakeAsyncByteStream([line]))

        client = _make_mock_client(_handler)
        provider = OllamaProvider(client=client, settings=Settings(APP_ENV="test"))
        async with client:
            collected = [
                chunk
                async for chunk in provider.stream_chat(
                    messages=[
                        LLMMessage(
                            role="assistant",
                            content="",
                            tool_calls=[
                                LLMToolCall(id="call_1", name="render_chart", arguments='{"a": 1}')
                            ],
                        ),
                        LLMMessage(
                            role="tool",
                            name="render_chart",
                            tool_call_id="call_1",
                            content='{"ok": true}',
                        ),
                    ],
                    model="gemma4:e2b",
                )
            ]

        assert captured_payload["think"] is False
        assert captured_payload["options"] == {"temperature": 0.7, "num_ctx": 4096}
        assert "tools" not in captured_payload
        assert captured_payload["messages"][0]["tool_calls"][0]["function"]["arguments"] == {
            "a": 1
        }
        assert captured_payload["messages"][1]["tool_call_id"] == "call_1"
        assert collected[-1].kind == "done"

    async def test_serialize_message_includes_images_only_when_non_empty(self) -> None:
        """Multimodal user ``images`` serialize to Ollama ``/api/chat`` wire format."""
        captured_payload: dict[str, Any] = {}

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_payload
            captured_payload = json.loads(request.content.decode("utf-8"))
            line = json.dumps({"model": "gemma4:e2b", "done": True}).encode("utf-8") + b"\n"
            return httpx.Response(200, stream=_FakeAsyncByteStream([line]))

        client = _make_mock_client(_handler)
        provider = OllamaProvider(client=client, settings=Settings(APP_ENV="test"))
        async with client:
            async for _ in provider.stream_chat(
                messages=[
                    LLMMessage(role="user", content="Plain text", images=None),
                    LLMMessage(role="user", content="Empty images", images=[]),
                    LLMMessage(
                        role="user",
                        content="Describe image",
                        images=["YmFzZTY0aW1hZ2U="],
                    ),
                ],
                model="gemma4:e2b",
            ):
                pass

        assert "images" not in captured_payload["messages"][0]
        assert "images" not in captured_payload["messages"][1]
        assert captured_payload["messages"][2]["images"] == ["YmFzZTY0aW1hZ2U="]

    async def test_sliding_window_preserves_leading_system_prompt(self) -> None:
        """Truncates history to ``MAX_HISTORY_MESSAGES`` while keeping leading system prompt."""
        captured_messages: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            nonlocal captured_messages
            captured_messages = json.loads(request.content.decode("utf-8"))["messages"]
            line = json.dumps({"model": "gemma4:e2b", "done": True}).encode("utf-8") + b"\n"
            return httpx.Response(200, stream=_FakeAsyncByteStream([line]))

        history = [LLMMessage(role="system", content="You are a concise assistant.")]
        for idx in range(20):
            role = "user" if idx % 2 == 0 else "assistant"
            history.append(LLMMessage(role=role, content=f"msg-{idx}"))

        client = _make_mock_client(_handler)
        provider = OllamaProvider(client=client, max_history_messages=16)
        async with client:
            async for _ in provider.stream_chat(messages=history, model="gemma4:e2b"):
                pass

        assert len(captured_messages) == 16
        assert captured_messages[0] == {
            "role": "system",
            "content": "You are a concise assistant.",
        }
        # 15 most recent non-system messages: msg-5 .. msg-19
        assert captured_messages[1]["content"] == "msg-5"
        assert captured_messages[-1]["content"] == "msg-19"

    async def test_stream_early_close_closes_underlying_http_stream(self) -> None:
        """Closing the async generator early immediately closes the HTTP stream."""
        byte_stream = _FakeAsyncByteStream(
            [
                json.dumps(
                    {"message": {"role": "assistant", "content": "One "}, "done": False}
                ).encode("utf-8")
                + b"\n",
                json.dumps(
                    {"message": {"role": "assistant", "content": "Two "}, "done": False}
                ).encode("utf-8")
                + b"\n",
            ]
        )

        def _handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=byte_stream)

        client = _make_mock_client(_handler)
        provider = OllamaProvider(client=client)
        async with client:
            gen = provider.stream_chat(
                messages=[LLMMessage(role="user", content="Hi")],
                model="gemma4:e2b",
            )
            first = await anext(gen)
            assert first.delta == "One "
            await gen.aclose()

        assert byte_stream.closed is True

    async def test_stream_errors_map_to_llm_provider_error(self) -> None:
        """Timeouts, connection failures, HTTP 500, and malformed NDJSON raise LLMProviderError."""

        def _timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        client_timeout = _make_mock_client(_timeout_handler)
        async with client_timeout:
            with pytest.raises(LLMProviderError, match="timed out"):
                async for _ in OllamaProvider(client=client_timeout).stream_chat(
                    messages=[LLMMessage(role="user", content="hi")],
                    model="gemma4:e2b",
                ):
                    pass

        def _connect_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        client_connect = _make_mock_client(_connect_handler)
        async with client_connect:
            with pytest.raises(LLMProviderError, match="Unable to connect"):
                async for _ in OllamaProvider(client=client_connect).stream_chat(
                    messages=[LLMMessage(role="user", content="hi")],
                    model="gemma4:e2b",
                ):
                    pass

        def _http_500_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, json={"error": "cuda oom"})

        client_500 = _make_mock_client(_http_500_handler)
        async with client_500:
            with pytest.raises(LLMProviderError, match="Ollama HTTP 500: cuda oom"):
                async for _ in OllamaProvider(client=client_500).stream_chat(
                    messages=[LLMMessage(role="user", content="hi")],
                    model="gemma4:e2b",
                ):
                    pass

        def _bad_json_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, stream=_FakeAsyncByteStream([b"{not-json\n"]))

        client_bad_json = _make_mock_client(_bad_json_handler)
        async with client_bad_json:
            with pytest.raises(LLMProviderError, match="Malformed JSON"):
                async for _ in OllamaProvider(client=client_bad_json).stream_chat(
                    messages=[LLMMessage(role="user", content="hi")],
                    model="gemma4:e2b",
                ):
                    pass

        def _stream_error_handler(_request: httpx.Request) -> httpx.Response:
            line = json.dumps({"error": "model not found"}).encode("utf-8") + b"\n"
            return httpx.Response(200, stream=_FakeAsyncByteStream([line]))

        client_stream_err = _make_mock_client(_stream_error_handler)
        async with client_stream_err:
            with pytest.raises(LLMProviderError, match="model not found"):
                async for _ in OllamaProvider(client=client_stream_err).stream_chat(
                    messages=[LLMMessage(role="user", content="hi")],
                    model="gemma4:e2b",
                ):
                    pass


class TestOllamaModelDiscoveryAndFactory:
    """Tests for ``/api/tags`` discovery, unreachable fallback, and provider factory."""

    async def test_list_models_parses_tags_payload(self) -> None:
        """Parses ``/api/tags`` models with name, size_bytes, and ``available=True``."""

        def _handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/api/tags"
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "gemma4:e2b", "size": 4600000000},
                        {"name": "gemma4:e4b", "size": 6600000000},
                    ]
                },
            )

        client = _make_mock_client(_handler)
        provider = OllamaProvider(client=client, default_model="gemma4:e2b")
        async with client:
            models = await provider.list_models()
            healthy = await provider.health_check()

        assert healthy is True
        assert models == [
            LLMModelInfo(name="gemma4:e2b", size_bytes=4600000000, available=True),
            LLMModelInfo(name="gemma4:e4b", size_bytes=6600000000, available=True),
        ]

    @pytest.mark.parametrize("failure_mode", ["connect", "timeout", "http_500", "bad_json"])
    async def test_list_models_unreachable_returns_unavailable_fallback(
        self,
        failure_mode: str,
    ) -> None:
        """Gracefully returns fallback default model with ``available=False`` on failure."""

        def _handler(request: httpx.Request) -> httpx.Response:
            if failure_mode == "connect":
                raise httpx.ConnectError("down", request=request)
            if failure_mode == "timeout":
                raise httpx.ReadTimeout("slow", request=request)
            if failure_mode == "http_500":
                return httpx.Response(503, text="Service unavailable")
            return httpx.Response(200, content=b"not-json")

        client = _make_mock_client(_handler)
        provider = OllamaProvider(client=client, default_model="gemma4:e2b")
        async with client:
            models = await provider.list_models()
            healthy = await provider.health_check()

        assert healthy is False
        assert models == [LLMModelInfo(name="gemma4:e2b", size_bytes=None, available=False)]

    def test_build_llm_provider_factory(self) -> None:
        """Selects ``MockLLMProvider`` or ``OllamaProvider`` and rejects unknown providers."""
        mock_provider = build_llm_provider(Settings(APP_ENV="test", LLM_PROVIDER="mock"))
        assert isinstance(mock_provider, MockLLMProvider)

        ollama_provider = build_llm_provider(Settings(APP_ENV="test", LLM_PROVIDER="ollama"))
        assert isinstance(ollama_provider, OllamaProvider)

        with pytest.raises(LLMProviderError, match="Unsupported LLM_PROVIDER"):
            build_llm_provider(Settings(APP_ENV="test", LLM_PROVIDER="unknown-llm"))
