"""Abstract LLM provider contracts and streaming chunk data structures.

Defines provider-agnostic message, tool-call, streaming chunk, and model
metadata DTOs consumed by ``OllamaProvider``, ``MockLLMProvider``, and future
chat orchestration services without coupling business logic to HTTP transports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field


class LLMToolCall(BaseModel):
    """Normalized tool/function invocation emitted by or sent to an LLM."""

    id: str
    name: str
    # WHY: Local models occasionally emit stringified JSON for tool arguments;
    # keeping `dict | str` here lets downstream parsers repair malformed payloads.
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class LLMMessage(BaseModel):
    """Single conversation turn passed into ``BaseLLMProvider.stream_chat``."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    # WHY: Ollama /api/chat accepts base64-encoded images on multimodal user turns.
    images: list[str] | None = None
    tool_calls: list[LLMToolCall] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class LLMChunk(BaseModel):
    """Typed streaming event emitted by an ``BaseLLMProvider`` implementation."""

    kind: Literal["thinking", "token", "tool_call", "done"]
    delta: str = ""
    tool_call: LLMToolCall | None = None
    model: str | None = None
    prompt_tokens: int = 0
    eval_tokens: int = 0
    finish_reason: str | None = None


class LLMModelInfo(BaseModel):
    """Discovered model metadata returned by ``BaseLLMProvider.list_models``."""

    name: str
    size_bytes: int | None = None
    available: bool = True


class BaseLLMProvider(ABC):
    """Abstract base class for async streaming LLM backends."""

    @property
    @abstractmethod
    def provider_name(self) -> Literal["ollama", "mock"]:
        """Return the canonical identifier of this provider (``ollama`` or ``mock``)."""

    @abstractmethod
    def stream_chat(
        self,
        *,
        messages: Sequence[LLMMessage],
        model: str,
        temperature: float = 0.7,
        enable_thinking: bool = False,
        tools: Sequence[dict[str, Any]] | None = None,
        num_ctx: int | None = None,
    ) -> AsyncIterator[LLMChunk]:
        """Stream normalized ``LLMChunk`` events for a chat completion request.

        Parameters
        ----------
        messages:
            Ordered conversation history (system, user, assistant, and tool turns).
        model:
            Target model identifier (for example ``gemma4:e2b``).
        temperature:
            Sampling temperature in ``[0.0, 2.0]``.
        enable_thinking:
            Whether reasoning/thinking traces should be requested from the model.
        tools:
            Optional JSON-schema tool definitions exposed to the model.
        num_ctx:
            Optional context window override; defaults to provider configuration.

        Yields
        ------
        LLMChunk
            Sequential thinking, token, tool-call, and terminal ``done`` chunks.
        """

    @abstractmethod
    async def list_models(self) -> list[LLMModelInfo]:
        """Return available or configured models from the underlying provider."""

    async def health_check(self) -> bool:
        """Return ``True`` when the provider has at least one reachable model."""
        models = await self.list_models()
        return any(item.available for item in models)
