"""Typed Pydantic v2 schemas for the 9-event SSE streaming protocol.

Provides 1:1 contract alignment with ``docs/HLD-BACKEND.md`` Section 6 and the
frontend ``ReadableStream`` SSE parser, plus ``format_sse_event`` for
standards-compliant ``event: <name>\\ndata: <json>\\n\\n`` framing.
"""

from __future__ import annotations

import json
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.schemas.rich_block import ChartPayload, ChoiceItem, ImagePayload


class SSEMetaData(BaseModel):
    """Payload for ``event: meta`` emitted before assistant generation begins."""

    conversation_id: UUID
    conversation_title: str
    user_message_id: UUID
    assistant_message_id: UUID
    model: str


class SSEThinkingData(BaseModel):
    """Payload for ``event: thinking`` streaming reasoning deltas."""

    delta: str


class SSETokenData(BaseModel):
    """Payload for ``event: token`` streaming Markdown answer deltas."""

    delta: str


class SSEToolCallData(BaseModel):
    """Payload for ``event: tool_call`` announcing an invoked tool."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class SSEToolResultData(BaseModel):
    """Payload for ``event: tool_result`` reporting tool execution outcome."""

    id: str
    name: str
    result: dict[str, Any] = Field(default_factory=dict)
    latency_ms: int = Field(ge=0)


class SSERichBlockData(BaseModel):
    """Payload for ``event: rich_block`` delivering a chart or image block."""

    type: Literal["chart", "image"]
    payload: ChartPayload | ImagePayload

    @model_validator(mode="after")
    def _validate_payload_matches_type(self) -> SSERichBlockData:
        """Ensure ``payload`` conforms to the declared ``type`` variant."""
        if self.type == "chart" and not isinstance(self.payload, ChartPayload):
            self.payload = ChartPayload.model_validate(self.payload.model_dump())
        elif self.type == "image" and not isinstance(self.payload, ImagePayload):
            self.payload = ImagePayload.model_validate(self.payload.model_dump())
        return self


class SSEChoicesData(BaseModel):
    """Payload for ``event: choices`` delivering follow-up suggestion chips."""

    items: list[ChoiceItem] = Field(min_length=1)


class SSETokenUsage(BaseModel):
    """Token and timing telemetry attached to ``event: done`` and ``token_usage``."""

    prompt_tokens: int = Field(ge=0)
    eval_tokens: int = Field(ge=0)
    ttft_ms: int = Field(ge=0)
    tokens_per_sec: float = Field(ge=0.0)
    cache_status: Literal["hit", "miss"]


class SSEDoneData(BaseModel):
    """Payload for ``event: done`` emitted when generation finishes or stops."""

    message_id: UUID
    is_stopped: bool = False
    usage: SSETokenUsage


class SSEErrorData(BaseModel):
    """Payload for ``event: error`` emitted on mid-stream failure."""

    code: str
    message: str


def format_sse_event(event_name: str, data: BaseModel | dict[str, Any]) -> str:
    """Serialize an event name and payload into an SSE frame string.

    Parameters
    ----------
    event_name:
        Canonical SSE event identifier (e.g. ``meta``, ``token``, ``done``).
    data:
        Pydantic v2 model or JSON-serializable dictionary payload.

    Returns
    -------
    str
        Formatted ``event: <name>\\ndata: <json>\\n\\n`` frame.
    """
    if not event_name or "\n" in event_name or "\r" in event_name:
        raise ValueError("SSE event_name must be a non-empty single-line string")

    if isinstance(data, BaseModel):
        payload_json = data.model_dump_json()
    else:
        payload_json = json.dumps(data, default=str, ensure_ascii=False)

    return f"event: {event_name}\ndata: {payload_json}\n\n"
