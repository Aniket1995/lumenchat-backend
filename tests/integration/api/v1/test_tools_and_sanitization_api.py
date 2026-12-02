"""Phase B3.2 integration tests for tool parser healing, iteration caps, and XSS."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

import httpx
from fastapi import FastAPI

from app.core.dependencies import get_llm_provider
from app.llm.base import BaseLLMProvider, LLMChunk, LLMMessage, LLMModelInfo, LLMToolCall
from tests.integration.api.v1.test_ollama_wire_and_tools_api import (
    _parse_sse_body,
    _register_and_create_conv,
    api_client,  # noqa: F401
    pg_engine,  # noqa: F401
)


class _ScriptedProvider(BaseLLMProvider):
    """Scripted multi-turn provider returning predetermined chunk sequences."""

    def __init__(self, turns: list[list[LLMChunk]]) -> None:
        self._turns = list(turns)
        self.recorded_tools_arg: list[bool] = []

    @property
    def provider_name(self) -> Literal["ollama", "mock"]:
        return "mock"

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(name="gemma4:e2b", size_bytes=0, available=True)]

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
        del messages, model, temperature, enable_thinking, num_ctx
        self.recorded_tools_arg.append(bool(tools))
        chunks = self._turns.pop(0) if self._turns else [LLMChunk(kind="done")]
        for chunk in chunks:
            yield chunk


class TestToolsAndSanitizationE2E:
    """Phase B3.2 integration tests for tool repair, MAX_TOOL_ITERATIONS, and XSS."""

    async def test_self_healing_tool_parser_and_malformed_recovery_e2e(
        self,
        api_client: tuple[httpx.AsyncClient, Any, FastAPI],  # noqa: F811
    ) -> None:
        """Fenced/trailing-comma tool args heal; broken tool args recover via ``tool_result``."""
        client, _factory, test_app = api_client
        _uid, headers, conv_id = await _register_and_create_conv(
            client,
            email="self-heal@example.com",
        )

        fenced_chart_args = (
            "```json\n"
            '{"chart_type": "pie", "title": "Share", "x_key": "k", '
            '"series": [{"key": "v", "label": "Val",}], '
            '"data": [{"k": "A", "v": 70}, {"k": "B", "v": 30},],}\n'
            "```"
        )
        provider = _ScriptedProvider(
            turns=[
                [
                    LLMChunk(
                        kind="tool_call",
                        tool_call=LLMToolCall(
                            id="call_bad",
                            name="render_chart",
                            arguments="not valid json at all",
                        ),
                    ),
                    LLMChunk(
                        kind="tool_call",
                        tool_call=LLMToolCall(
                            id="call_healed",
                            name="render_chart",
                            arguments=fenced_chart_args,
                        ),
                    ),
                    LLMChunk(kind="done", prompt_tokens=10, eval_tokens=10),
                ],
                [
                    LLMChunk(kind="token", delta="Recovered cleanly."),
                    LLMChunk(kind="done", prompt_tokens=12, eval_tokens=4),
                ],
            ]
        )
        test_app.dependency_overrides[get_llm_provider] = lambda: provider

        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={"content": "Heal tool args"},
        ) as resp:
            assert resp.status_code == 200
            events = _parse_sse_body((await resp.aread()).decode("utf-8"))

        tool_results = [p for n, p in events if n == "tool_result"]
        assert len(tool_results) == 2
        assert tool_results[0]["result"]["status"] == "error"
        assert tool_results[1]["result"]["status"] == "ok"
        rich_blocks = [p for n, p in events if n == "rich_block"]
        assert len(rich_blocks) == 1
        assert rich_blocks[0]["payload"]["chart_type"] == "pie"
        assert events[-1][0] == "done"

    async def test_max_tool_iterations_cap_e2e(
        self,
        api_client: tuple[httpx.AsyncClient, Any, FastAPI],  # noqa: F811
    ) -> None:
        """Stops invoking tools after ``MAX_TOOL_ITERATIONS=3`` and runs ``tools=None`` pass."""
        client, _factory, test_app = api_client
        _uid, headers, conv_id = await _register_and_create_conv(
            client,
            email="max-iter@example.com",
        )
        tool_turn = [
            LLMChunk(
                kind="tool_call",
                tool_call=LLMToolCall(
                    id="call_loop",
                    name="render_diagram",
                    arguments={"title": "Step", "nodes": ["A", "B"]},
                ),
            ),
            LLMChunk(kind="done", prompt_tokens=5, eval_tokens=5),
        ]
        final_turn = [
            LLMChunk(kind="token", delta="Final summary."),
            LLMChunk(kind="done", prompt_tokens=5, eval_tokens=4),
        ]
        provider = _ScriptedProvider(turns=[tool_turn, tool_turn, tool_turn, final_turn])
        test_app.dependency_overrides[get_llm_provider] = lambda: provider

        resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Loop tools"},
        )
        assert resp.status_code == 200
        assert provider.recorded_tools_arg == [True, True, True, False]
        assert resp.json()["assistant_message"]["content"] == "Final summary."
        assert len(resp.json()["assistant_message"]["rich_blocks"]) == 4

    async def test_image_url_sanitization_svg_xss_escape_and_fallback_choices_e2e(
        self,
        api_client: tuple[httpx.AsyncClient, Any, FastAPI],  # noqa: F811
    ) -> None:
        """Strips unsafe Markdown images, escapes SVG XSS, and adds 3-chip fallback."""
        client, _factory, test_app = api_client
        _uid, headers, conv_id = await _register_and_create_conv(
            client,
            email="sanitize-e2e@example.com",
        )
        markdown_mix = (
            "Safe1: ![ok1](https://cdn.example.com/a.png)\n"
            "Safe2: ![ok2](/assets/logo.png)\n"
            "Safe3: ![ok3](data:image/png;base64,AAAA)\n"
            "Bad1: ![x1](javascript:alert(1))\n"
            "Bad2: ![x2](http://insecure.example.com/a.png)\n"
            "Bad3: ![x3](data:image/svg+xml;base64,PHN2Zz4=)\n"
        )
        provider = _ScriptedProvider(
            turns=[
                [
                    LLMChunk(
                        kind="tool_call",
                        tool_call=LLMToolCall(
                            id="call_svg",
                            name="render_diagram",
                            arguments={
                                "title": '<script>alert("xss")</script>',
                                "nodes": ["<img onerror=alert(1)>", "Safe"],
                            },
                        ),
                    ),
                    LLMChunk(kind="done", prompt_tokens=8, eval_tokens=8),
                ],
                [
                    LLMChunk(kind="token", delta=markdown_mix),
                    LLMChunk(kind="done", prompt_tokens=10, eval_tokens=10),
                ],
            ]
        )
        test_app.dependency_overrides[get_llm_provider] = lambda: provider

        sync_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Show python code and diagram"},
        )
        assert sync_resp.status_code == 200
        assistant = sync_resp.json()["assistant_message"]
        assert "https://cdn.example.com/a.png" in assistant["content"]
        assert "/assets/logo.png" in assistant["content"]
        assert "data:image/png;base64,AAAA" in assistant["content"]
        assert "javascript:" not in assistant["content"]
        assert "http://insecure.example.com" not in assistant["content"]
        assert "data:image/svg+xml" not in assistant["content"]

        svg = assistant["rich_blocks"][0]["payload"]["svg"]
        assert "<script>" not in svg.lower()
        assert "&lt;script&gt;" in svg
        choices_block = assistant["rich_blocks"][1]
        assert choices_block["type"] == "choices"
        assert len(choices_block["payload"]["items"]) == 3
