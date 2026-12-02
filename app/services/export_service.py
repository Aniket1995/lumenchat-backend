"""Deterministic conversation export service supporting Markdown and JSON."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from app.core.exceptions import NotFoundError
from app.models.attachment import Attachment
from app.models.conversation import Conversation
from app.models.message import Message
from app.repositories.conversation_repository import ConversationRepository
from app.schemas.attachment import AttachmentOut
from app.services.chat_helpers import safe_message_attachments

logger = logging.getLogger(__name__)
ExportFormat = Literal["md", "json"]

_UNSAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")
_MULTI_HYPHEN_RE = re.compile(r"-{2,}")
_MAX_FILENAME_SLUG_LEN = 60


@dataclass(frozen=True, slots=True)
class ExportedConversation:
    """Serialized conversation artifact ready for HTTP attachment delivery."""

    content: str
    media_type: str
    filename: str


def _build_safe_filename(title: str, export_format: ExportFormat) -> str:
    """Derive a safe ASCII attachment filename free of header-injection characters.

    WHY: ``Content-Disposition: attachment; filename="..."`` rejects or breaks on
    quotes, newlines, path separators, ``..`` traversal sequences, and arbitrary
    Unicode in older HTTP clients.
    """
    ascii_title = title.encode("ascii", "ignore").decode("ascii")
    # WHY: Disallow `.` inside the title slug and collapse repeated hyphens so
    # path-traversal tokens (e.g. `../../`) cannot survive as `..` sequences.
    collapsed = _UNSAFE_FILENAME_CHARS_RE.sub("-", ascii_title)
    slug = _MULTI_HYPHEN_RE.sub("-", collapsed).strip("-_").lower()
    if not slug:
        slug = "conversation"
    slug = slug[:_MAX_FILENAME_SLUG_LEN].rstrip("-_") or "conversation"
    return f"{slug}.{export_format}"


def _format_chart_block(payload: dict[str, Any]) -> list[str]:
    """Render a canonical ``ChartBlock`` payload into readable Markdown."""
    title = str(payload.get("title") or "Chart")
    chart_type = str(payload.get("chart_type") or "chart")
    lines = [f"### Chart: {title} ({chart_type})"]

    series = payload.get("series")
    if isinstance(series, list) and series:
        series_desc = ", ".join(
            f"{item.get('label', item.get('key', 'series'))} (`{item.get('key', '')}`)"
            for item in series
            if isinstance(item, dict)
        )
        if series_desc:
            lines.append(f"- **Series:** {series_desc}")

    data = payload.get("data")
    if isinstance(data, list) and data:
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(data, indent=2, ensure_ascii=False))
        lines.append("```")

    return lines


def _format_image_block(payload: dict[str, Any]) -> list[str]:
    """Render a canonical ``ImageBlock`` payload into readable Markdown."""
    alt = str(payload.get("alt") or "Image")
    caption = payload.get("caption")
    url = payload.get("url")
    svg = payload.get("svg")

    lines = [f"### Image: {alt}"]
    if isinstance(url, str) and url:
        lines.append(f"![{alt}]({url})")
    if isinstance(svg, str) and svg:
        lines.append(f"*(Inline SVG diagram included: {len(svg)} chars)*")
    if isinstance(caption, str) and caption:
        lines.append(f"*{caption}*")
    return lines


def _format_choices_block(payload: dict[str, Any]) -> list[str]:
    """Render a canonical ``ChoicesBlock`` payload into a Markdown list."""
    items = payload.get("items")
    lines = ["### Suggested Follow-ups"]
    if isinstance(items, list) and items:
        for item in items:
            if isinstance(item, dict):
                label = str(item.get("label") or item.get("id") or "Choice")
                prompt = str(item.get("prompt") or "").strip()
                if prompt:
                    lines.append(f"- **{label}**: {prompt}")
                else:
                    lines.append(f"- {label}")
    return lines


def _format_rich_blocks_markdown(rich_blocks: list[dict[str, Any]]) -> list[str]:
    """Format canonical ``rich_blocks`` entries into Markdown sections."""
    lines: list[str] = []
    for block in rich_blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        payload = block.get("payload")
        safe_payload = payload if isinstance(payload, dict) else {}

        lines.append("")
        if block_type == "chart":
            lines.extend(_format_chart_block(safe_payload))
        elif block_type == "image":
            lines.extend(_format_image_block(safe_payload))
        elif block_type == "choices":
            lines.extend(_format_choices_block(safe_payload))
        else:
            lines.append(f"### Rich Block ({block_type or 'unknown'})")
            lines.append("```json")
            lines.append(json.dumps(block, indent=2, ensure_ascii=False))
            lines.append("```")
    return lines


def _format_attachments_markdown(attachments: list[Attachment]) -> list[str]:
    """Render message file attachments into a concise Markdown bullet list."""
    lines = ["", "**Attachments:**"]
    for att in attachments:
        meta = [att.kind, f"{att.size_bytes} bytes"]
        if att.kind == "image" and att.width is not None and att.height is not None:
            meta.append(f"{att.width}x{att.height}")
        if att.kind == "pdf" and att.page_count is not None:
            meta.append(f"{att.page_count} pages")
        lines.append(f"- `{att.filename}` ({', '.join(meta)})")
    return lines


def _render_markdown(
    conversation: Conversation,
    messages: list[Message],
    *,
    exported_at: datetime,
) -> str:
    """Serialize a conversation and its chronological messages as Markdown."""
    lines: list[str] = [
        f"# {conversation.title}",
        "",
        f"- **Conversation ID:** `{conversation.id}`",
        f"- **Model:** `{conversation.model}`",
        f"- **Pinned:** {'Yes' if conversation.is_pinned else 'No'}",
        f"- **Created:** {conversation.created_at.isoformat()}",
        f"- **Updated:** {conversation.updated_at.isoformat()}",
        f"- **Exported:** {exported_at.isoformat()}",
        "",
        "---",
    ]

    if not messages:
        lines.extend(["", "*No messages in this conversation.*", ""])
        return "\n".join(lines)

    for msg in messages:
        role_label = "User" if msg.role == "user" else "Assistant"
        stopped_suffix = " [stopped]" if msg.is_stopped else ""
        lines.extend(
            [
                "",
                f"## {role_label} ({msg.created_at.isoformat()}){stopped_suffix}",
            ]
        )

        if msg.thinking:
            lines.extend(
                [
                    "",
                    "<details>",
                    "<summary>Thinking</summary>",
                    "",
                    msg.thinking,
                    "",
                    "</details>",
                ]
            )

        if msg.content:
            lines.extend(["", msg.content])
        elif msg.is_stopped:
            lines.extend(["", "*[Generation stopped before output]*"])

        attachments = safe_message_attachments(msg)
        if attachments:
            lines.extend(_format_attachments_markdown(attachments))

        if msg.rich_blocks:
            lines.extend(_format_rich_blocks_markdown(msg.rich_blocks))

        lines.extend(["", "---"])

    lines.append("")
    return "\n".join(lines)


def _render_json(
    conversation: Conversation,
    messages: list[Message],
    *,
    exported_at: datetime,
) -> str:
    """Serialize a conversation and its chronological messages as formatted JSON."""
    payload: dict[str, Any] = {
        "id": str(conversation.id),
        "user_id": str(conversation.user_id),
        "title": conversation.title,
        "model": conversation.model,
        "is_pinned": conversation.is_pinned,
        "created_at": conversation.created_at.isoformat(),
        "updated_at": conversation.updated_at.isoformat(),
        "exported_at": exported_at.isoformat(),
        "messages": [
            {
                "id": str(msg.id),
                "sequence": msg.sequence,
                "role": msg.role,
                "content": msg.content,
                "thinking": msg.thinking,
                "rich_blocks": msg.rich_blocks,
                "feedback": msg.feedback,
                "is_stopped": msg.is_stopped,
                "token_usage": msg.token_usage,
                "attachments": [
                    AttachmentOut.from_orm_model(att).model_dump(mode="json")
                    for att in safe_message_attachments(msg)
                ],
                "created_at": msg.created_at.isoformat(),
            }
            for msg in messages
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


class ExportService:
    """Service generating downloadable Markdown and JSON conversation transcripts."""

    def __init__(self, conversation_repo: ConversationRepository) -> None:
        """Initialize ``ExportService`` with a ``ConversationRepository``."""
        self._conversation_repo = conversation_repo

    async def export_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        export_format: ExportFormat,
    ) -> ExportedConversation:
        """Export a user-owned conversation as Markdown (``md``) or JSON (``json``).

        Raises
        ------
        NotFoundError
            If the conversation does not exist or belongs to another user.
        """
        conversation = await self._conversation_repo.get_by_id_for_user(
            conversation_id,
            user_id,
        )
        if conversation is None:
            logger.warning(
                "Export denied/not found conv_id=%s user_id=%s format=%s",
                conversation_id,
                user_id,
                export_format,
            )
            raise NotFoundError("Conversation not found")

        messages = await self._conversation_repo.list_ordered_messages_for_export(
            conversation_id,
            user_id,
        )
        exported_at = datetime.now(UTC)
        filename = _build_safe_filename(conversation.title, export_format)
        logger.info(
            "Exported conversation conv_id=%s user_id=%s format=%s messages=%s filename=%s",
            conversation_id,
            user_id,
            export_format,
            len(messages),
            filename,
        )

        if export_format == "json":
            return ExportedConversation(
                content=_render_json(conversation, messages, exported_at=exported_at),
                media_type="application/json",
                filename=filename,
            )

        return ExportedConversation(
            content=_render_markdown(conversation, messages, exported_at=exported_at),
            media_type="text/markdown; charset=utf-8",
            filename=filename,
        )
