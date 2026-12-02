"""Unit tests for ``MockLLMProvider`` deterministic triggers and model listing."""

from __future__ import annotations

import json

from app.llm.base import LLMChunk, LLMMessage, LLMModelInfo
from app.llm.mock_provider import MockLLMProvider


async def _collect(
    provider: MockLLMProvider,
    *,
    messages: list[LLMMessage],
    enable_thinking: bool = False,
    tools: list[dict[str, object]] | None = None,
) -> list[LLMChunk]:
    """Collect all ``LLMChunk`` items emitted by ``provider.stream_chat``."""
    return [
        chunk
        async for chunk in provider.stream_chat(
            messages=messages,
            model="gemma4:e2b",
            enable_thinking=enable_thinking,
            tools=tools,
        )
    ]


class TestMockLLMProvider:
    """Deterministic behavior tests for ``MockLLMProvider``."""

    async def test_list_models_and_health_check(self) -> None:
        """Returns deterministic available mock models and healthy status."""
        provider = MockLLMProvider(default_model="gemma4:e2b")
        assert provider.provider_name == "mock"
        assert await provider.health_check() is True

        models = await provider.list_models()
        assert models == [
            LLMModelInfo(name="gemma4:e2b", size_bytes=0, available=True),
            LLMModelInfo(name="mock-fast", size_bytes=0, available=True),
        ]

    async def test_normal_text_multi_chunk_without_thinking(self) -> None:
        """Streams multi-chunk text and omits thinking chunks when disabled."""
        provider = MockLLMProvider()
        chunks = await _collect(
            provider,
            messages=[LLMMessage(role="user", content="Explain FastAPI dependencies")],
            enable_thinking=False,
        )

        thinking = [c for c in chunks if c.kind == "thinking"]
        tokens = [c for c in chunks if c.kind == "token"]
        done = [c for c in chunks if c.kind == "done"]

        assert thinking == []
        assert len(tokens) >= 2
        assert "deterministic" in "".join(c.delta for c in tokens).lower()
        assert len(done) == 1
        assert done[0].model == "gemma4:e2b"
        assert done[0].eval_tokens > 0

    async def test_thinking_tokens_emitted_when_enabled(self) -> None:
        """Emits thinking chunks prior to answer tokens when ``enable_thinking=True``."""
        provider = MockLLMProvider()
        chunks = await _collect(
            provider,
            messages=[LLMMessage(role="user", content="Summarize caching")],
            enable_thinking=True,
        )

        kinds = [c.kind for c in chunks]
        assert kinds[0] == "thinking"
        assert "token" in kinds
        assert kinds[-1] == "done"

    async def test_fenced_chart_block_trigger_conforms_to_chart_payload(self) -> None:
        """Emits a valid fenced ```` ```chart ```` JSON block when tools are absent."""
        provider = MockLLMProvider()
        chunks = await _collect(
            provider,
            messages=[LLMMessage(role="user", content="Show me a bar chart of latency")],
        )

        assert all(c.kind != "tool_call" for c in chunks)
        full_text = "".join(c.delta for c in chunks if c.kind == "token")
        assert "```chart\n" in full_text
        json_block = full_text.split("```chart\n", 1)[1].split("\n```", 1)[0]
        payload = json.loads(json_block)
        assert payload["chart_type"] == "bar"
        assert payload["x_key"] == "month"
        assert isinstance(payload["series"], list) and len(payload["series"]) == 1
        assert isinstance(payload["data"], list) and len(payload["data"]) == 3

    async def test_render_chart_tool_call_trigger_when_tools_provided(self) -> None:
        """Emits ``render_chart`` tool_call when tool schema is exposed."""
        provider = MockLLMProvider()
        tools = [{"type": "function", "function": {"name": "render_chart"}}]
        chunks = await _collect(
            provider,
            messages=[LLMMessage(role="user", content="Plot monthly latency chart")],
            tools=tools,
        )

        tool_chunks = [c for c in chunks if c.kind == "tool_call"]
        assert len(tool_chunks) == 1
        assert tool_chunks[0].tool_call is not None
        assert tool_chunks[0].tool_call.name == "render_chart"
        args = tool_chunks[0].tool_call.arguments
        assert isinstance(args, dict)
        assert args["chart_type"] == "bar"
        assert args["x_key"] == "month"
        assert chunks[-1].kind == "done"

    async def test_render_diagram_tool_call_trigger(self) -> None:
        """Emits ``render_diagram`` tool_call on diagram/svg keywords."""
        provider = MockLLMProvider()
        chunks = await _collect(
            provider,
            messages=[LLMMessage(role="user", content="Draw an SVG architecture diagram")],
        )

        tool_chunks = [c for c in chunks if c.kind == "tool_call"]
        assert len(tool_chunks) == 1
        assert tool_chunks[0].tool_call is not None
        assert tool_chunks[0].tool_call.name == "render_diagram"
        assert isinstance(tool_chunks[0].tool_call.arguments, dict)
        assert "nodes" in tool_chunks[0].tool_call.arguments

    async def test_present_choices_tool_call_trigger(self) -> None:
        """Emits ``present_choices`` tool_call on choices/options/suggest keywords."""
        provider = MockLLMProvider()
        chunks = await _collect(
            provider,
            messages=[LLMMessage(role="user", content="Suggest next choices for me")],
        )

        tool_chunks = [c for c in chunks if c.kind == "tool_call"]
        assert len(tool_chunks) == 1
        assert tool_chunks[0].tool_call is not None
        assert tool_chunks[0].tool_call.name == "present_choices"
        args = tool_chunks[0].tool_call.arguments
        assert isinstance(args, dict)
        assert len(args["items"]) == 3

    async def test_tool_response_turn_emits_final_text_without_looping(self) -> None:
        """Follow-up turn ending with ``role='tool'`` returns text instead of another tool_call."""
        provider = MockLLMProvider()
        chunks = await _collect(
            provider,
            messages=[
                LLMMessage(role="user", content="Draw a diagram"),
                LLMMessage(role="tool", name="render_diagram", tool_call_id="c1", content="{}"),
            ],
        )

        assert all(c.kind != "tool_call" for c in chunks)
        assert any(c.kind == "token" for c in chunks)
        assert chunks[-1].kind == "done"

    async def test_slow_stream_emits_multiple_chunks_and_supports_early_close(self) -> None:
        """Slow/abort prompt paces multiple chunks so early ``aclose()`` truncates cleanly."""
        provider = MockLLMProvider(slow_chunk_delay=0.005, slow_chunk_count=10)
        gen = provider.stream_chat(
            messages=[LLMMessage(role="user", content="Run a slow abort test")],
            model="gemma4:e2b",
        )
        received: list[LLMChunk] = []
        for _ in range(3):
            received.append(await anext(gen))
        await gen.aclose()

        assert len(received) == 3
        assert all(c.kind == "token" for c in received)

    async def test_slow_stream_completes_with_done_chunk(self) -> None:
        """Draining slow stream yields all configured token chunks and final ``done``."""
        provider = MockLLMProvider(slow_chunk_delay=0.001, slow_chunk_count=3)
        chunks = await _collect(
            provider,
            messages=[LLMMessage(role="user", content="Run a slow test to completion")],
        )
        assert [c.kind for c in chunks] == ["token", "token", "token", "done"]
        assert chunks[-1].eval_tokens == 6

    async def test_multimodal_vision_and_pdf_responses_are_deterministic(self) -> None:
        """Vision ``images`` and ``[Attached PDF: ...]`` context yield deterministic replies."""
        provider = MockLLMProvider()

        vision_chunks = await _collect(
            provider,
            messages=[
                LLMMessage(
                    role="user",
                    content="What is shown here?",
                    images=["ZmFrZV9wbmc=", "ZmFrZV9qcGc="],
                )
            ],
        )
        vision_text = "".join(c.delta for c in vision_chunks if c.kind == "token")
        assert "I inspected the attached image(s) (2)" in vision_text
        assert vision_chunks[-1].kind == "done"

        pdf_chunks = await _collect(
            provider,
            messages=[
                LLMMessage(
                    role="user",
                    content=(
                        "Summarize key figures\n\n"
                        "[Attached PDF: q4_report.pdf (3 pages)]\n"
                        "Revenue grew 28% year over year."
                    ),
                )
            ],
        )
        pdf_text = "".join(c.delta for c in pdf_chunks if c.kind == "token")
        assert "q4_report.pdf" in pdf_text
        assert "Revenue grew 28%" in pdf_text

        combined_chunks = await _collect(
            provider,
            messages=[
                LLMMessage(
                    role="user",
                    content=(
                        "Compare both\n\n"
                        "[Attached PDF: spec.pdf (1 pages)]\nArchitecture overview"
                    ),
                    images=["aW1n"],
                )
            ],
        )
        combined_text = "".join(c.delta for c in combined_chunks if c.kind == "token")
        assert "I inspected the attached image(s) (1)" in combined_text
        assert "spec.pdf" in combined_text

        # Existing tool triggers still fire cleanly even when attachments are present.
        chart_chunks = await _collect(
            provider,
            messages=[
                LLMMessage(
                    role="user",
                    content="Render a chart from this image",
                    images=["aW1n"],
                )
            ],
            tools=[{"type": "function", "function": {"name": "render_chart"}}],
        )
        assert any(
            c.kind == "tool_call" and c.tool_call is not None and c.tool_call.name == "render_chart"
            for c in chart_chunks
        )
