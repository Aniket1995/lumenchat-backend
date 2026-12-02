"""Deterministic offline LLM provider for unit tests, CI, and local UI dev.

Simulates streaming thinking tokens, multi-chunk Markdown responses, fenced
```` ```chart ```` payloads, canonical tool calls (``render_chart``,
``render_diagram``, ``present_choices``), and slow streams for abort testing.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

from app.llm.base import (
    BaseLLMProvider,
    LLMChunk,
    LLMMessage,
    LLMModelInfo,
    LLMToolCall,
)

_DEFAULT_CHART_PAYLOAD: dict[str, Any] = {
    "chart_type": "bar",
    "title": "Monthly Latency",
    "x_key": "month",
    "series": [
        {"key": "p95_ms", "label": "P95 (ms)", "color": "#1976d2"},
    ],
    "data": [
        {"month": "Jan", "p95_ms": 120},
        {"month": "Feb", "p95_ms": 98},
        {"month": "Mar", "p95_ms": 84},
    ],
}

_DEFAULT_DIAGRAM_ARGS: dict[str, Any] = {
    "title": "Platform Request Flow",
    "subtitle": "Deterministic Mock Diagram",
    "nodes": ["Client", "FastAPI", "Service Layer", "PostgreSQL"],
}

_DEFAULT_CHOICES_ARGS: dict[str, Any] = {
    "items": [
        {
            "id": "c1",
            "label": "Explain details",
            "prompt": "Explain the main concepts in more detail.",
        },
        {
            "id": "c2",
            "label": "Show chart",
            "prompt": "Visualize this data as a bar chart.",
        },
        {
            "id": "c3",
            "label": "Next steps",
            "prompt": "What are the recommended next steps?",
        },
    ]
}


def _extract_tool_names(tools: Sequence[dict[str, Any]] | None) -> set[str]:
    """Extract function names from Ollama/OpenAI-style JSON tool definitions."""
    if not tools:
        return set()
    names: set[str] = set()
    for tool in tools:
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            names.add(str(fn["name"]))
        elif tool.get("name"):
            names.add(str(tool["name"]))
    return names


def _last_user_prompt(messages: Sequence[LLMMessage]) -> str:
    """Return the most recent ``role == 'user'`` message content, or empty string."""
    for message in reversed(messages):
        if message.role == "user":
            return message.content
    return messages[-1].content if messages else ""


class MockLLMProvider(BaseLLMProvider):
    """Deterministic offline ``BaseLLMProvider`` requiring no Ollama daemon."""

    def __init__(
        self,
        *,
        default_model: str = "gemma4:e2b",
        slow_chunk_delay: float = 0.03,
        slow_chunk_count: int = 15,
    ) -> None:
        """Configure deterministic mock model defaults and slow-stream pacing.

        Parameters
        ----------
        default_model:
            Primary model identifier advertised in ``list_models()``.
        slow_chunk_delay:
            Per-chunk ``asyncio.sleep`` duration (seconds) for ``slow``/``abort`` prompts.
        slow_chunk_count:
            Number of chunks emitted during a slow stream.
        """
        self._default_model = default_model
        self._slow_chunk_delay = slow_chunk_delay
        self._slow_chunk_count = slow_chunk_count

    @property
    def provider_name(self) -> Literal["ollama", "mock"]:
        """Return ``"mock"`` as the active provider identifier."""
        return "mock"

    async def list_models(self) -> list[LLMModelInfo]:
        """Return a deterministic list of available mock models."""
        models = [LLMModelInfo(name=self._default_model, size_bytes=0, available=True)]
        if self._default_model != "mock-fast":
            models.append(LLMModelInfo(name="mock-fast", size_bytes=0, available=True))
        return models

    async def health_check(self) -> bool:
        """Return ``True`` because the in-process mock provider is always available."""
        return True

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
        """Yield deterministic ``LLMChunk`` streams driven by prompt keywords."""
        del temperature, num_ctx  # Accepted for BaseLLMProvider interface parity.

        prompt_tokens = max(1, sum(max(1, len(m.content.split())) for m in messages))

        if enable_thinking:
            yield LLMChunk(kind="thinking", delta="Analyzing request context. ")
            yield LLMChunk(kind="thinking", delta="Formulating deterministic response.")

        # WHY: When ChatStreamService invokes stream_chat again after executing a
        # tool (last message is role="tool"), returning final text instead of
        # re-emitting the tool_call prevents infinite tool-loop iterations.
        if messages and messages[-1].role == "tool":
            summary_parts = [
                "Here is the completed result ",
                "incorporating the tool output.",
            ]
            for part in summary_parts:
                yield LLMChunk(kind="token", delta=part)
            yield LLMChunk(
                kind="done",
                model=model,
                prompt_tokens=prompt_tokens,
                eval_tokens=12,
                finish_reason="stop",
            )
            return

        prompt_text = _last_user_prompt(messages)
        prompt_lower = prompt_text.lower()
        tool_names = _extract_tool_names(tools)

        if "slow" in prompt_lower or "abort" in prompt_lower:
            eval_count = 0
            for idx in range(1, self._slow_chunk_count + 1):
                await asyncio.sleep(self._slow_chunk_delay)
                eval_count += 2
                yield LLMChunk(kind="token", delta=f"Chunk {idx} ")
            yield LLMChunk(
                kind="done",
                model=model,
                prompt_tokens=prompt_tokens,
                eval_tokens=eval_count,
                finish_reason="stop",
            )
            return

        if "diagram" in prompt_lower or "svg" in prompt_lower:
            yield LLMChunk(
                kind="tool_call",
                tool_call=LLMToolCall(
                    id="call_mock_diagram_1",
                    name="render_diagram",
                    arguments=dict(_DEFAULT_DIAGRAM_ARGS),
                ),
            )
            yield LLMChunk(
                kind="done",
                model=model,
                prompt_tokens=prompt_tokens,
                eval_tokens=18,
                finish_reason="tool_calls",
            )
            return

        if "choices" in prompt_lower or "options" in prompt_lower or "suggest" in prompt_lower:
            yield LLMChunk(
                kind="tool_call",
                tool_call=LLMToolCall(
                    id="call_mock_choices_1",
                    name="present_choices",
                    arguments=dict(_DEFAULT_CHOICES_ARGS),
                ),
            )
            yield LLMChunk(
                kind="done",
                model=model,
                prompt_tokens=prompt_tokens,
                eval_tokens=18,
                finish_reason="tool_calls",
            )
            return

        if "chart" in prompt_lower or "graph" in prompt_lower or "plot" in prompt_lower:
            use_tool = (
                "fenced" not in prompt_lower
                and ("render_chart" in tool_names or "render_chart" in prompt_lower)
            )
            if use_tool:
                yield LLMChunk(
                    kind="tool_call",
                    tool_call=LLMToolCall(
                        id="call_mock_chart_1",
                        name="render_chart",
                        arguments=dict(_DEFAULT_CHART_PAYLOAD),
                    ),
                )
                yield LLMChunk(
                    kind="done",
                    model=model,
                    prompt_tokens=prompt_tokens,
                    eval_tokens=20,
                    finish_reason="tool_calls",
                )
                return

            fenced_chart = (
                "Here is the requested chart:\n\n"
                "```chart\n"
                f"{json.dumps(_DEFAULT_CHART_PAYLOAD, indent=2)}\n"
                "```\n"
            )
            midpoint = len(fenced_chart) // 2
            yield LLMChunk(kind="token", delta=fenced_chart[:midpoint])
            yield LLMChunk(kind="token", delta=fenced_chart[midpoint:])
            yield LLMChunk(
                kind="done",
                model=model,
                prompt_tokens=prompt_tokens,
                eval_tokens=32,
                finish_reason="stop",
            )
            return

        snippet = prompt_text.strip()[:40] or "your request"
        text_chunks = [
            "Hello! ",
            "This is a deterministic ",
            f"mock response for: {snippet}.",
        ]
        for delta in text_chunks:
            yield LLMChunk(kind="token", delta=delta)

        yield LLMChunk(
            kind="done",
            model=model,
            prompt_tokens=prompt_tokens,
            eval_tokens=14,
            finish_reason="stop",
        )
