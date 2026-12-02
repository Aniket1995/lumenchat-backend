"""Pure helper functions and internal DTOs for chat turn orchestration.

Keeps ``chat_stream_service.py`` concise and modular by encapsulating
deterministic title derivation, LLM message history assembly, telemetry
computation, and response finalization.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from sqlalchemy import inspect as sa_inspect

from app.core.exceptions import LLMProviderError
from app.llm.base import LLMMessage
from app.llm.tool_parser import (
    build_fallback_choices,
    extract_fenced_charts,
    sanitize_markdown_images,
)
from app.models.attachment import Attachment
from app.models.message import Message
from app.schemas.rich_block import ChartBlock, ChoicesBlock, RichBlock
from app.schemas.sse import SSETokenUsage

DEFAULT_CONVERSATION_TITLE = "New Chat"
MAX_AUTO_TITLE_LENGTH = 60
DEFAULT_MAX_PDF_CONTEXT_CHARS = 12000
DEFAULT_MAX_VISION_TURNS = 2
ATTACHMENT_FALLBACK_PROMPT = "Analyze the attached file(s)."


@dataclass(slots=True)
class PreparedChatTurn:
    """Validated, pre-stream turn context ready for LLM execution."""

    conversation_id: uuid.UUID
    conversation_title: str
    user_message: Message
    assistant_message_id: uuid.UUID
    model: str
    temperature: float
    enable_thinking: bool
    llm_messages: list[LLMMessage]
    user_prompt: str
    cache_status: Literal["hit", "miss"] = "miss"
    persisted_assistant_message: Message | None = None
    stale_storage_keys: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TurnAccumulator:
    """Mutable state collected across bounded LLM streaming iterations."""

    thinking_parts: list[str] = field(default_factory=list)
    content_parts: list[str] = field(default_factory=list)
    rich_blocks: list[RichBlock] = field(default_factory=list)
    explicit_choices: ChoicesBlock | None = None
    prompt_tokens: int = 0
    eval_tokens: int = 0
    first_chunk_at: float | None = None
    assistant_persisted: bool = False


@dataclass(frozen=True, slots=True)
class FinalizedAssistantPayload:
    """Post-processed assistant message fields ready for DB persistence."""

    content: str
    thinking: str | None
    fenced_charts: list[ChartBlock]
    choices_block: ChoicesBlock | None
    all_blocks: list[RichBlock]
    rich_blocks_json: list[dict[str, Any]] | None


def safe_message_attachments(msg: Message) -> list[Attachment]:
    """Return loaded ``Message.attachments`` without triggering async lazy loads.

    WHY: Async SQLAlchemy raises ``MissingGreenlet`` when accessing an unloaded
    relationship attribute outside a greenlet context; returning ``[]`` when
    unloaded keeps unit/non-eager callers safe.
    """
    if hasattr(msg, "_sa_instance_state"):
        state = sa_inspect(msg)
        if "attachments" in state.unloaded:
            return []
    return list(getattr(msg, "attachments", []) or [])


def _truncate_title(text: str, max_length: int) -> str:
    """Truncate ``text`` cleanly to ``max_length`` characters with ``...``."""
    if len(text) <= max_length:
        return text
    return f"{text[: max_length - 3].rstrip()}..."


def derive_conversation_title(
    prompt: str,
    *,
    attachments: Sequence[Attachment] | None = None,
    max_length: int = MAX_AUTO_TITLE_LENGTH,
) -> str:
    """Deterministically derive a concise conversation title in 0ms.

    Collapses internal whitespace runs and truncates with ``...`` when the
    collapsed prompt exceeds ``max_length`` characters. Falls back to attached
    filenames (e.g. ``"Image: diagram.png"`` or ``"PDF: report.pdf"``) when
    ``prompt`` is empty.
    """
    collapsed = " ".join(prompt.split())
    if collapsed:
        return _truncate_title(collapsed, max_length)
    if attachments:
        first = attachments[0]
        prefix = "Image" if first.kind == "image" else "PDF"
        raw_title = (
            f"{prefix}: {first.filename}"
            if len(attachments) == 1
            else f"{prefix}: {first.filename} (+{len(attachments) - 1})"
        )
        return _truncate_title(raw_title, max_length)
    return DEFAULT_CONVERSATION_TITLE


def resolve_effective_model(
    *,
    request_model: str | None,
    conversation_model: str | None,
    settings_default_model: str | None,
    app_default_model: str,
) -> str:
    """Resolve model precedence: ``request > conversation > user_settings > app``."""
    for candidate in (
        request_model,
        conversation_model,
        settings_default_model,
        app_default_model,
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return app_default_model


def _allocate_pdf_sections(
    visible_messages: Sequence[Message],
    *,
    max_pdf_context_chars: int,
) -> dict[int, list[str]]:
    """Format PDF attachment blocks newest-first within ``max_pdf_context_chars``."""
    remaining_chars = max(0, max_pdf_context_chars)
    sections_by_index: dict[int, list[str]] = {}
    # WHY: Allocating the character budget from newest turn to oldest ensures the
    # active PDF receives full context while preventing older PDFs from overflowing num_ctx.
    for idx in range(len(visible_messages) - 1, -1, -1):
        msg = visible_messages[idx]
        if msg.role != "user":
            continue
        pdfs = [att for att in safe_message_attachments(msg) if att.kind == "pdf"]
        if not pdfs:
            continue
        sections: list[str] = []
        for att in pdfs:
            pages = f"{att.page_count} pages" if att.page_count is not None else "unknown pages"
            header = f"[Attached PDF: {att.filename} ({pages})]"
            raw_text = (att.extracted_text or "").strip()
            if not raw_text:
                body = "(scanned PDF with no selectable text)"
            elif remaining_chars <= 0:
                body = "(omitted: PDF context budget reached)"
            elif len(raw_text) > remaining_chars:
                suffix = "\n...[truncated]"
                if remaining_chars > len(suffix):
                    body = f"{raw_text[: remaining_chars - len(suffix)]}{suffix}"
                else:
                    body = raw_text[:remaining_chars]
                remaining_chars = 0
            else:
                body = raw_text
                remaining_chars -= len(raw_text)
            sections.append(f"{header}\n{body}")
        sections_by_index[idx] = sections
    return sections_by_index


def build_llm_history(
    visible_messages: Sequence[Message],
    *,
    system_prompt: str | None = None,
    encode_image: Callable[[Attachment], str] | None = None,
    max_pdf_context_chars: int = DEFAULT_MAX_PDF_CONTEXT_CHARS,
    max_vision_turns: int = DEFAULT_MAX_VISION_TURNS,
) -> list[LLMMessage]:
    """Convert visible messages, system prompt, and attachments into ``LLMMessage``s."""
    history: list[LLMMessage] = []
    if system_prompt and system_prompt.strip():
        history.append(LLMMessage(role="system", content=system_prompt.strip()))

    image_turn_indices = [
        idx
        for idx, msg in enumerate(visible_messages)
        if msg.role == "user"
        and any(att.kind == "image" for att in safe_message_attachments(msg))
    ]
    # WHY: Limiting base64 image payloads to the latest N vision turns preserves
    # 6 GB VRAM headroom on gemma4:e2b across long multimodal conversations.
    vision_indices = (
        set(image_turn_indices[-max_vision_turns:])
        if encode_image is not None and max_vision_turns > 0
        else set()
    )
    pdf_sections_by_index = _allocate_pdf_sections(
        visible_messages,
        max_pdf_context_chars=max_pdf_context_chars,
    )

    for idx, msg in enumerate(visible_messages):
        if msg.role == "assistant":
            history.append(LLMMessage(role="assistant", content=msg.content))
            continue
        if msg.role != "user":
            continue

        attachments = safe_message_attachments(msg)
        content = msg.content.strip()
        if not content and attachments:
            content = ATTACHMENT_FALLBACK_PROMPT
        pdf_sections = pdf_sections_by_index.get(idx)
        if pdf_sections:
            content = f"{content}\n\n" + "\n\n".join(pdf_sections)

        images: list[str] | None = None
        if idx in vision_indices and encode_image is not None:
            encoded = [encode_image(att) for att in attachments if att.kind == "image"]
            images = encoded or None

        history.append(LLMMessage(role="user", content=content, images=images))
    return history


def compute_token_usage(
    *,
    prompt_tokens: int,
    eval_tokens: int,
    started_at: float,
    first_chunk_at: float | None,
    finished_at: float,
    cache_status: str = "miss",
) -> SSETokenUsage:
    """Compute TTFT, throughput, and token usage telemetry for ``event: done``."""
    ttft_source = first_chunk_at if first_chunk_at is not None else finished_at
    ttft_ms = max(0, int(round((ttft_source - started_at) * 1000)))
    elapsed_sec = max(finished_at - started_at, 1e-6)
    tokens_per_sec = round(max(0, eval_tokens) / elapsed_sec, 2)
    normalized_cache = "hit" if cache_status == "hit" else "miss"
    return SSETokenUsage(
        prompt_tokens=max(0, prompt_tokens),
        eval_tokens=max(0, eval_tokens),
        ttft_ms=ttft_ms,
        tokens_per_sec=tokens_per_sec,
        cache_status=normalized_cache,
    )


def finalize_assistant_output(
    accumulator: TurnAccumulator,
    *,
    user_prompt: str,
    is_stopped: bool,
) -> FinalizedAssistantPayload:
    """Extract fenced charts, sanitize Markdown images, and resolve choice chips.

    WHY: Aborted/stopped turns preserve partial content and any already-collected
    blocks without fabricating fallback follow-up chips.
    """
    raw_content = "".join(accumulator.content_parts)
    cleaned_content, fenced_charts = extract_fenced_charts(raw_content)
    final_content = sanitize_markdown_images(cleaned_content)
    thinking_text = "".join(accumulator.thinking_parts) or None

    all_blocks: list[RichBlock] = [*accumulator.rich_blocks, *fenced_charts]
    choices_block: ChoicesBlock | None = None
    if not is_stopped:
        choices_block = accumulator.explicit_choices or build_fallback_choices(
            user_prompt,
            final_content,
        )
        all_blocks.append(choices_block)
    elif accumulator.explicit_choices is not None:
        choices_block = accumulator.explicit_choices
        all_blocks.append(choices_block)

    rich_blocks_json = [block.model_dump() for block in all_blocks] if all_blocks else None
    return FinalizedAssistantPayload(
        content=final_content,
        thinking=thinking_text,
        fenced_charts=fenced_charts,
        choices_block=choices_block,
        all_blocks=all_blocks,
        rich_blocks_json=rich_blocks_json,
    )


def classify_llm_error_code(exc: LLMProviderError) -> str:
    """Map an ``LLMProviderError`` to the canonical SSE ``error.code``."""
    lowered = exc.detail.lower()
    if "timed out" in lowered or "timeout" in lowered:
        return "LLM_TIMEOUT"
    return "LLM_ERROR"
