"""Bounded LLM streaming iteration and tool execution helpers for chat turns."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import anyio
from pydantic import BaseModel

from app.core.config import Settings
from app.core.exceptions import LLMProviderError
from app.llm.base import BaseLLMProvider, LLMMessage, LLMToolCall
from app.llm.tool_parser import extract_fenced_charts
from app.llm.tools.chart_tool import RENDER_CHART_TOOL_DEFINITION
from app.llm.tools.registry import execute_tool, get_tool_definitions
from app.schemas.rich_block import ChartBlock, ChoicesBlock, ImageBlock
from app.schemas.sse import (
    SSEChoicesData,
    SSEDoneData,
    SSEErrorData,
    SSEMetaData,
    SSERichBlockData,
    SSEThinkingData,
    SSETokenData,
    SSETokenUsage,
    SSEToolCallData,
    SSEToolResultData,
)
from app.services.chat_helpers import (
    FinalizedAssistantPayload,
    PreparedChatTurn,
    TurnAccumulator,
    classify_llm_error_code,
)

logger = logging.getLogger(__name__)
DisconnectCheck = Callable[[], Awaitable[bool]]
PersistCallback = Callable[
    [TurnAccumulator, bool, float],
    Awaitable[tuple[FinalizedAssistantPayload, SSETokenUsage]],
]


@dataclass(slots=True)
class IterationOutcome:
    """Result of one streamed LLM provider call prior to tool execution."""

    tool_calls: list[LLMToolCall] = field(default_factory=list)
    text_parts: list[str] = field(default_factory=list)
    aborted: bool = False


_CHART_INTENT_RE = re.compile(
    r"\b(?:charts?|graphs?|plots?|histograms?|bar\s+chart|line\s+chart|pie\s+chart|area\s+chart|visuali[sz](?:e|ing|ation)s?)\b",
    re.IGNORECASE,
)
_DANGLING_CHART_PROMISE_RE = re.compile(
    r"(?:here\s+is|below\s+is|following\s+is|here's)\s+(?:a|an|the)\s+(?:summary\s+|comparative\s+|bar\s+|line\s+|pie\s+)?chart\b",
    re.IGNORECASE,
)


def _should_attempt_chart_recovery(
    *,
    llm_provider: BaseLLMProvider,
    prepared: PreparedChatTurn,
    acc: TurnAccumulator,
    aborted: bool,
) -> bool:
    """Return True when an Ollama turn asked/promised a chart but emitted none."""
    if aborted or getattr(llm_provider, "provider_name", None) != "ollama":
        return False
    if any(isinstance(b, ChartBlock) for b in acc.rich_blocks):
        return False
    assistant_text = "".join(acc.content_parts).strip()
    if not assistant_text:
        return False
    if extract_fenced_charts(assistant_text)[1]:
        return False
    return bool(
        _CHART_INTENT_RE.search(prepared.user_prompt)
        or _DANGLING_CHART_PROMISE_RE.search(assistant_text)
    )


async def _recover_missing_chart_events(
    *,
    llm_provider: BaseLLMProvider,
    prepared: PreparedChatTurn,
    llm_messages: Sequence[LLMMessage],
    num_ctx: int,
    acc: TurnAccumulator,
    is_disconnected: DisconnectCheck | None,
    set_active_stream: Callable[[AsyncIterator[Any] | None], None],
) -> AsyncIterator[tuple[str, BaseModel]]:
    """Run one fast think=False pass forcing structured ``render_chart`` output."""
    assistant_text = "".join(acc.content_parts).strip()
    # WHY: Small local models occasionally emit prose ending in "Here is a chart:"
    # without firing `tool_calls`. A single think=False tool-focused pass yields
    # real metrics matching the assistant's own summary in ~1s without guessing.
    recovery_messages = [
        *llm_messages,
        LLMMessage(role="assistant", content=assistant_text),
        LLMMessage(
            role="user",
            content=(
                "Call the render_chart tool right now to visualize the key numeric metrics "
                "from your summary above. Provide top-level chart_type, title, x_key, "
                "series, and flat data rows."
            ),
        ),
    ]
    recovery_acc = TurnAccumulator(
        first_chunk_at=acc.first_chunk_at,
        prompt_tokens=acc.prompt_tokens,
        eval_tokens=acc.eval_tokens,
    )
    recovery_outcome = IterationOutcome()
    async for _ev in stream_llm_iteration(
        llm_provider=llm_provider,
        prepared=prepared,
        llm_messages=recovery_messages,
        tools=[RENDER_CHART_TOOL_DEFINITION],
        num_ctx=num_ctx,
        allow_tools=True,
        acc=recovery_acc,
        outcome=recovery_outcome,
        is_disconnected=is_disconnected,
        set_active_stream=set_active_stream,
    ):
        pass
    acc.eval_tokens = recovery_acc.eval_tokens
    chart_calls = [tc for tc in recovery_outcome.tool_calls if tc.name == "render_chart"]
    if not chart_calls:
        return
    tool_msgs: list[LLMMessage] = []
    async for event_pair in execute_iteration_tools(
        tool_calls=chart_calls[:1],
        acc=acc,
        tool_messages_out=tool_msgs,
        is_disconnected=is_disconnected,
    ):
        yield event_pair


async def close_stream_quietly(stream: AsyncIterator[Any] | None) -> None:
    """Close an active async LLM stream iterator if it exposes ``aclose``."""
    if stream is None:
        return
    aclose = getattr(stream, "aclose", None)
    if callable(aclose):
        await aclose()


async def stream_llm_iteration(
    *,
    llm_provider: BaseLLMProvider,
    prepared: PreparedChatTurn,
    llm_messages: Sequence[LLMMessage],
    tools: Sequence[dict[str, Any]] | None,
    num_ctx: int,
    allow_tools: bool,
    acc: TurnAccumulator,
    outcome: IterationOutcome,
    is_disconnected: DisconnectCheck | None,
    set_active_stream: Callable[[AsyncIterator[Any] | None], None],
) -> AsyncIterator[tuple[str, BaseModel]]:
    """Stream one LLM response pass, updating ``acc``/``outcome`` and yielding events."""
    active_stream = llm_provider.stream_chat(
        messages=llm_messages,
        model=prepared.model,
        temperature=prepared.temperature,
        enable_thinking=prepared.enable_thinking,
        tools=tools,
        num_ctx=num_ctx,
    )
    set_active_stream(active_stream)

    try:
        async for chunk in active_stream:
            if is_disconnected is not None and await is_disconnected():
                outcome.aborted = True
                break

            if chunk.kind in ("thinking", "token", "tool_call"):
                if acc.first_chunk_at is None:
                    acc.first_chunk_at = time.perf_counter()

            if chunk.kind == "thinking" and chunk.delta:
                acc.thinking_parts.append(chunk.delta)
                yield ("thinking", SSEThinkingData(delta=chunk.delta))
            elif chunk.kind == "token" and chunk.delta:
                acc.content_parts.append(chunk.delta)
                outcome.text_parts.append(chunk.delta)
                yield ("token", SSETokenData(delta=chunk.delta))
            elif chunk.kind == "tool_call" and chunk.tool_call is not None:
                if allow_tools:
                    outcome.tool_calls.append(chunk.tool_call)
            elif chunk.kind == "done":
                if chunk.prompt_tokens:
                    acc.prompt_tokens = chunk.prompt_tokens
                acc.eval_tokens += chunk.eval_tokens
    finally:
        await close_stream_quietly(active_stream)
        set_active_stream(None)


async def execute_iteration_tools(
    *,
    tool_calls: Sequence[LLMToolCall],
    acc: TurnAccumulator,
    tool_messages_out: list[LLMMessage],
    is_disconnected: DisconnectCheck | None,
) -> AsyncIterator[tuple[str, BaseModel]]:
    """Execute one round of tool calls, yielding SSE events and appending tool messages."""
    for tc in tool_calls:
        if is_disconnected is not None and await is_disconnected():
            return

        raw_args_dict = (
            dict(tc.arguments) if isinstance(tc.arguments, dict) else {"raw": tc.arguments}
        )
        yield (
            "tool_call",
            SSEToolCallData(id=tc.id, name=tc.name, arguments=raw_args_dict),
        )

        tool_start = time.perf_counter()
        exec_result = execute_tool(tc.name, tc.arguments)
        latency_ms = max(0, int(round((time.perf_counter() - tool_start) * 1000)))
        logger.info(
            "Executed tool call id=%s name=%s success=%s latency_ms=%s",
            tc.id,
            tc.name,
            exec_result.success,
            latency_ms,
        )

        yield (
            "tool_result",
            SSEToolResultData(
                id=tc.id,
                name=tc.name,
                result=exec_result.result,
                latency_ms=latency_ms,
            ),
        )

        if isinstance(exec_result.rich_block, (ChartBlock, ImageBlock)):
            acc.rich_blocks.append(exec_result.rich_block)
            yield (
                "rich_block",
                SSERichBlockData(
                    type=exec_result.rich_block.type,
                    payload=exec_result.rich_block.payload,
                ),
            )
        elif isinstance(exec_result.rich_block, ChoicesBlock):
            acc.explicit_choices = exec_result.rich_block

        tool_messages_out.append(
            LLMMessage(
                role="tool",
                name=tc.name,
                tool_call_id=tc.id,
                content=json.dumps(exec_result.result),
            )
        )


async def generate_turn_events(
    *,
    prepared: PreparedChatTurn,
    llm_provider: BaseLLMProvider,
    app_settings: Settings,
    persist_assistant: PersistCallback,
    is_disconnected: DisconnectCheck | None = None,
    raise_on_llm_error: bool = False,
) -> AsyncIterator[tuple[str, BaseModel]]:
    """Execute the bounded tool/LLM loop and yield typed ``(event, payload)`` pairs."""
    yield (
        "meta",
        SSEMetaData(
            conversation_id=prepared.conversation_id,
            conversation_title=prepared.conversation_title,
            user_message_id=prepared.user_message.id,
            assistant_message_id=prepared.assistant_message_id,
            model=prepared.model,
        ),
    )

    acc = TurnAccumulator()
    started_at = time.perf_counter()
    llm_messages = list(prepared.llm_messages)
    tool_definitions = get_tool_definitions()
    max_tool_iterations = max(1, app_settings.MAX_TOOL_ITERATIONS)
    active_stream: AsyncIterator[Any] | None = None
    aborted = False

    def _set_active_stream(stream: AsyncIterator[Any] | None) -> None:
        nonlocal active_stream
        active_stream = stream

    try:
        # WHY: Allow up to MAX_TOOL_ITERATIONS tool rounds plus one final
        # `tools=None` pass so multi-tool chains still end with a text summary.
        for iteration in range(max_tool_iterations + 1):
            if is_disconnected is not None and await is_disconnected():
                aborted = True
                break

            allow_tools = iteration < max_tool_iterations
            outcome = IterationOutcome()
            async for event_pair in stream_llm_iteration(
                llm_provider=llm_provider,
                prepared=prepared,
                llm_messages=llm_messages,
                tools=tool_definitions if allow_tools else None,
                num_ctx=app_settings.OLLAMA_NUM_CTX,
                allow_tools=allow_tools,
                acc=acc,
                outcome=outcome,
                is_disconnected=is_disconnected,
                set_active_stream=_set_active_stream,
            ):
                yield event_pair

            if outcome.aborted:
                aborted = True
                break
            if not outcome.tool_calls or not allow_tools:
                break

            executed_tool_messages: list[LLMMessage] = []
            async for event_pair in execute_iteration_tools(
                tool_calls=outcome.tool_calls,
                acc=acc,
                tool_messages_out=executed_tool_messages,
                is_disconnected=is_disconnected,
            ):
                yield event_pair

            if len(executed_tool_messages) < len(outcome.tool_calls):
                aborted = True
                break

            llm_messages.append(
                LLMMessage(
                    role="assistant",
                    content="".join(outcome.text_parts),
                    tool_calls=outcome.tool_calls,
                )
            )
            llm_messages.extend(executed_tool_messages)

        if _should_attempt_chart_recovery(
            llm_provider=llm_provider,
            prepared=prepared,
            acc=acc,
            aborted=aborted,
        ):
            async for event_pair in _recover_missing_chart_events(
                llm_provider=llm_provider,
                prepared=prepared,
                llm_messages=llm_messages,
                num_ctx=app_settings.OLLAMA_NUM_CTX,
                acc=acc,
                is_disconnected=is_disconnected,
                set_active_stream=_set_active_stream,
            ):
                yield event_pair

    except LLMProviderError as exc:
        await close_stream_quietly(active_stream)
        logger.warning(
            "LLM provider failure conv_id=%s model=%s raise_sync=%s detail=%s",
            prepared.conversation_id,
            prepared.model,
            raise_on_llm_error,
            exc.detail,
        )
        if raise_on_llm_error:
            raise
        if not acc.assistant_persisted:
            await persist_assistant(acc, True, started_at)
        yield (
            "error",
            SSEErrorData(code=classify_llm_error_code(exc), message=exc.detail),
        )
        return
    except BaseException as exc:
        # WHY: Shield cleanup from AnyIO/ASGI task cancellation so an abrupt
        # client disconnect still closes the upstream LLM socket and persists
        # whatever partial content was already generated with is_stopped=True.
        logger.warning(
            "Chat stream interrupted conv_id=%s exc_type=%s; persisting stopped reply",
            prepared.conversation_id,
            type(exc).__name__,
        )
        with anyio.CancelScope(shield=True):
            await close_stream_quietly(active_stream)
            if not acc.assistant_persisted:
                await persist_assistant(acc, True, started_at)
        raise

    finalized, usage = await persist_assistant(acc, aborted, started_at)

    for chart_block in finalized.fenced_charts:
        yield (
            "rich_block",
            SSERichBlockData(type="chart", payload=chart_block.payload),
        )

    if not aborted and finalized.choices_block is not None:
        yield (
            "choices",
            SSEChoicesData(items=finalized.choices_block.payload.items),
        )

    yield (
        "done",
        SSEDoneData(
            message_id=prepared.assistant_message_id,
            is_stopped=aborted,
            usage=usage,
        ),
    )
