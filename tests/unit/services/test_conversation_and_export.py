"""Unit tests for conversation schemas, ``ConversationService``, and ``ExportService``."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, date, datetime
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.models.attachment import Attachment
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import UserSettings
from app.schemas.conversation import (
    ConversationCreate,
    ConversationOut,
    ConversationUpdate,
    PaginatedConversations,
)
from app.services.conversation_service import ConversationService
from app.services.export_service import ExportService, _build_safe_filename


def _make_app_settings(*, default_model: str = "gemma4:e2b") -> Settings:
    """Return isolated ``Settings`` for unit tests."""
    return Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="conversation-unit-test-secret-32-chars",
        OLLAMA_DEFAULT_MODEL=default_model,
    )


def _make_conversation(
    user_id: uuid.UUID,
    *,
    conversation_id: uuid.UUID | None = None,
    title: str = "New Chat",
    model: str = "gemma4:e2b",
    is_pinned: bool = False,
) -> Conversation:
    """Build an in-memory ``Conversation`` ORM instance for mocked returns."""
    now = datetime.now(UTC)
    return Conversation(
        id=conversation_id or uuid.uuid4(),
        user_id=user_id,
        title=title,
        model=model,
        is_pinned=is_pinned,
        created_at=now,
        updated_at=now,
    )


def _make_user_settings(
    user_id: uuid.UUID,
    *,
    default_model: str = "gemma4:e2b",
) -> UserSettings:
    """Build an in-memory ``UserSettings`` ORM instance."""
    return UserSettings(
        id=uuid.uuid4(),
        user_id=user_id,
        theme_mode="dark",
        default_model=default_model,
        system_prompt=None,
        temperature=0.7,
        stream_responses=True,
        enable_thinking=False,
        updated_at=datetime.now(UTC),
    )


def _make_message(
    conversation_id: uuid.UUID,
    *,
    sequence: int,
    role: str,
    content: str,
    thinking: str | None = None,
    rich_blocks: list[dict[str, object]] | None = None,
    feedback: str | None = None,
    is_stopped: bool = False,
    token_usage: dict[str, object] | None = None,
) -> Message:
    """Build an in-memory ``Message`` ORM instance."""
    return Message(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        sequence=sequence,
        role=role,
        content=content,
        thinking=thinking,
        rich_blocks=rich_blocks,
        feedback=feedback,
        is_stopped=is_stopped,
        token_usage=token_usage,
        created_at=datetime(2026, 12, 1, 10, sequence, 0, tzinfo=UTC),
    )


class TestConversationSchemas:
    """Validation checks for ``ConversationCreate`` and ``ConversationUpdate``."""

    def test_create_strips_whitespace_and_normalizes_blank_to_none(self) -> None:
        """Blank title/model normalize to ``None`` while non-empty strings strip."""
        blank = ConversationCreate(title="   ", model="  ")
        assert blank.title is None
        assert blank.model is None

        populated = ConversationCreate(title="  Architecture Plan  ", model="  gemma4:e4b ")
        assert populated.title == "Architecture Plan"
        assert populated.model == "gemma4:e4b"

        with pytest.raises(ValidationError):
            ConversationCreate(title="x" * 256)
        with pytest.raises(ValidationError):
            ConversationCreate(model="m" * 121)

    @pytest.mark.parametrize("field", ["title", "is_pinned", "model"])
    def test_update_rejects_explicit_null_and_blank_strings(self, field: str) -> None:
        """``ConversationUpdate`` rejects explicit JSON ``null`` and blank strings."""
        with pytest.raises(ValidationError, match="cannot be null"):
            ConversationUpdate.model_validate({field: None})

        with pytest.raises(ValidationError):
            ConversationUpdate(title="   ")
        with pytest.raises(ValidationError):
            ConversationUpdate(model="   ")

        valid = ConversationUpdate(title="  Renamed  ", is_pinned=True)
        assert valid.model_dump(exclude_unset=True) == {
            "title": "Renamed",
            "is_pinned": True,
        }


class TestConversationService:
    """Unit tests for ``ConversationService``."""

    async def test_list_conversations_maps_filters_and_pagination(self) -> None:
        """Forwards query filters and wraps ORM rows into ``PaginatedConversations``."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="Filtered Chat", is_pinned=True)
        conv_repo = AsyncMock()
        conv_repo.list_for_user.return_value = ([conv], 1)
        settings_repo = AsyncMock()

        service = ConversationService(conv_repo, settings_repo, _make_app_settings())
        result = await service.list_conversations(
            user_id,
            q="Filtered",
            date_from=date(2026, 12, 1),
            date_to=date(2026, 12, 5),
            limit=15,
            offset=5,
        )

        assert isinstance(result, PaginatedConversations)
        assert result.total == 1
        assert result.limit == 15
        assert result.offset == 5
        assert len(result.items) == 1
        assert result.items[0].title == "Filtered Chat"
        conv_repo.list_for_user.assert_awaited_once_with(
            user_id,
            q="Filtered",
            date_from=date(2026, 12, 1),
            date_to=date(2026, 12, 5),
            limit=15,
            offset=5,
        )

    async def test_create_defaults_title_and_inherits_user_settings_model(self) -> None:
        """Defaults title to ``New Chat`` and model to ``user_settings.default_model``."""
        user_id = uuid.uuid4()
        created = _make_conversation(user_id, title="New Chat", model="custom-gemma")
        conv_repo = AsyncMock()
        conv_repo.create_for_user.return_value = created
        settings_repo = AsyncMock()
        settings_repo.get_by_user_id.return_value = _make_user_settings(
            user_id,
            default_model="custom-gemma",
        )

        service = ConversationService(conv_repo, settings_repo, _make_app_settings())
        result = await service.create_conversation(user_id, ConversationCreate())

        assert isinstance(result, ConversationOut)
        assert result.title == "New Chat"
        assert result.model == "custom-gemma"
        conv_repo.create_for_user.assert_awaited_once_with(
            user_id,
            title="New Chat",
            model="custom-gemma",
        )

    async def test_create_auto_creates_missing_settings_and_respects_overrides(self) -> None:
        """Auto-creates missing ``UserSettings`` when model omitted, or uses explicit model."""
        user_id = uuid.uuid4()
        conv_repo = AsyncMock()
        conv_repo.create_for_user.return_value = _make_conversation(
            user_id,
            title="New Chat",
            model="gemma4:e2b",
        )
        settings_repo = AsyncMock()
        settings_repo.get_by_user_id.return_value = None
        settings_repo.create_default_for_user.return_value = _make_user_settings(
            user_id,
            default_model="gemma4:e2b",
        )

        service = ConversationService(conv_repo, settings_repo, _make_app_settings())
        await service.create_conversation(user_id, ConversationCreate())
        settings_repo.create_default_for_user.assert_awaited_once_with(
            user_id,
            default_model="gemma4:e2b",
        )

        # Explicit model skips settings lookup entirely
        settings_repo.get_by_user_id.reset_mock()
        conv_repo.create_for_user.return_value = _make_conversation(
            user_id,
            title="Custom",
            model="gemma4:e4b",
        )
        custom = await service.create_conversation(
            user_id,
            ConversationCreate(title="Custom", model="gemma4:e4b"),
        )
        assert custom.title == "Custom"
        assert custom.model == "gemma4:e4b"
        settings_repo.get_by_user_id.assert_not_awaited()

    async def test_missing_or_foreign_conversation_raises_not_found(self) -> None:
        """``get``, ``update``, and ``delete`` raise ``NotFoundError`` when missing/foreign."""
        user_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        conv_repo = AsyncMock()
        conv_repo.get_by_id_for_user.return_value = None
        conv_repo.update_for_user.return_value = None
        conv_repo.delete_for_user.return_value = False
        settings_repo = AsyncMock()

        service = ConversationService(conv_repo, settings_repo, _make_app_settings())

        with pytest.raises(NotFoundError):
            await service.get_conversation(user_id, conv_id)
        with pytest.raises(NotFoundError):
            await service.update_conversation(
                user_id,
                conv_id,
                ConversationUpdate(title="Renamed"),
            )
        with pytest.raises(NotFoundError):
            await service.delete_conversation(user_id, conv_id)

    async def test_delete_conversation_cleans_up_attachment_files_after_commit(self) -> None:
        """``delete_conversation`` deletes stored attachment binaries after DB commit."""
        user_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        conv_repo = AsyncMock()
        conv_repo.delete_for_user.return_value = True
        settings_repo = AsyncMock()
        attachment_repo = AsyncMock()
        attachment_repo.list_storage_keys_for_conversation.return_value = [
            f"{user_id}/a.png",
            f"{user_id}/b.pdf",
        ]
        deleted: list[str] = []
        attachment_service = AsyncMock()
        attachment_service.delete_storage_files = deleted.extend

        service = ConversationService(
            conv_repo,
            settings_repo,
            _make_app_settings(),
            attachment_repo=attachment_repo,
            attachment_service=attachment_service,
        )
        await service.delete_conversation(user_id, conv_id)
        assert deleted == [f"{user_id}/a.png", f"{user_id}/b.pdf"]


class TestExportService:
    """Unit tests for ``ExportService`` Markdown and JSON transcript formatting."""

    def test_safe_filename_sanitizes_unicode_quotes_and_empty_titles(self) -> None:
        """Sanitizes attachment filenames to safe ASCII without header-injection chars."""
        assert _build_safe_filename('My "Test"\r\nChat!', "md") == "my-test-chat.md"
        assert _build_safe_filename("🚀✨", "json") == "conversation.json"

    def test_safe_filename_strips_dot_traversal_and_repeated_hyphens(self) -> None:
        """Path-traversal ``..`` tokens and repeated separators never survive in slugs."""
        assert _build_safe_filename('Q1 "Summary"/../../Report 🚀', "md") == "q1-summary-report.md"
        assert _build_safe_filename("../../etc/passwd", "md") == "etc-passwd.md"
        assert _build_safe_filename("...", "md") == "conversation.md"
        assert _build_safe_filename("..--..", "json") == "conversation.json"

    async def test_export_missing_or_foreign_raises_not_found(self) -> None:
        """Missing or foreign conversation raises ``NotFoundError`` before reading messages."""
        conv_repo = AsyncMock()
        conv_repo.get_by_id_for_user.return_value = None

        service = ExportService(conv_repo)
        with pytest.raises(NotFoundError):
            await service.export_conversation(uuid.uuid4(), uuid.uuid4(), "md")
        conv_repo.list_ordered_messages_for_export.assert_not_awaited()

    async def test_export_markdown_formats_rich_blocks_thinking_and_stopped(self) -> None:
        """Markdown export formats metadata, thinking, stopped state, and rich blocks."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="Latency Analysis", is_pinned=True)
        messages = [
            _make_message(
                conv.id,
                sequence=1,
                role="user",
                content="Show me metrics and a diagram.",
            ),
            _make_message(
                conv.id,
                sequence=2,
                role="assistant",
                content="Here is the summary.",
                thinking="Checking p95 latency metrics.",
                is_stopped=True,
                rich_blocks=[
                    {
                        "type": "chart",
                        "payload": {
                            "chart_type": "bar",
                            "title": "Latency Chart",
                            "x_key": "stage",
                            "series": [{"key": "p95", "label": "P95 ms"}],
                            "data": [{"stage": "Warm", "p95": 120}],
                        },
                    },
                    {
                        "type": "image",
                        "payload": {
                            "url": "/assets/arch.png",
                            "svg": "<svg></svg>",
                            "alt": "System Diagram",
                            "caption": "4-layer architecture",
                        },
                    },
                    {
                        "type": "choices",
                        "payload": {
                            "items": [
                                {
                                    "id": "c1",
                                    "label": "Drill down",
                                    "prompt": "Explain warm stage",
                                },
                                {
                                    "id": "c2",
                                    "label": "Plain choice",
                                },
                            ]
                        },
                    },
                    {
                        "type": "custom_widget",
                        "payload": {"k": "v"},
                    },
                ],
            ),
            _make_message(
                conv.id,
                sequence=3,
                role="assistant",
                content="",
                is_stopped=True,
            ),
        ]

        conv_repo = AsyncMock()
        conv_repo.get_by_id_for_user.return_value = conv
        conv_repo.list_ordered_messages_for_export.return_value = messages

        service = ExportService(conv_repo)
        exported = await service.export_conversation(user_id, conv.id, "md")

        assert exported.media_type == "text/markdown; charset=utf-8"
        assert exported.filename == "latency-analysis.md"
        assert "# Latency Analysis" in exported.content
        assert "**Pinned:** Yes" in exported.content
        assert "## User" in exported.content
        assert "## Assistant" in exported.content
        assert "[stopped]" in exported.content
        assert "<summary>Thinking</summary>" in exported.content
        assert "Checking p95 latency metrics." in exported.content
        assert "### Chart: Latency Chart (bar)" in exported.content
        assert '"p95": 120' in exported.content
        assert "![System Diagram](/assets/arch.png)" in exported.content
        assert "Inline SVG diagram included" in exported.content
        assert "*4-layer architecture*" in exported.content
        assert "**Drill down**: Explain warm stage" in exported.content
        assert "- Plain choice" in exported.content
        assert "### Rich Block (custom_widget)" in exported.content
        assert "*[Generation stopped before output]*" in exported.content

    async def test_export_markdown_handles_empty_conversation(self) -> None:
        """Markdown export renders a clean empty-state note when there are no messages."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="Empty Chat")
        conv_repo = AsyncMock()
        conv_repo.get_by_id_for_user.return_value = conv
        conv_repo.list_ordered_messages_for_export.return_value = []

        service = ExportService(conv_repo)
        exported = await service.export_conversation(user_id, conv.id, "md")
        assert "*No messages in this conversation.*" in exported.content

    async def test_export_json_formats_metadata_and_chronological_messages(self) -> None:
        """JSON export emits structured conversation metadata and message records."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="JSON Thread", model="gemma4:e2b")
        msg = _make_message(
            conv.id,
            sequence=1,
            role="user",
            content="Hello JSON",
            token_usage={"prompt_tokens": 10},
        )

        conv_repo = AsyncMock()
        conv_repo.get_by_id_for_user.return_value = conv
        conv_repo.list_ordered_messages_for_export.return_value = [msg]

        service = ExportService(conv_repo)
        exported = await service.export_conversation(user_id, conv.id, "json")

        assert exported.media_type == "application/json"
        assert exported.filename == "json-thread.json"

        parsed = json.loads(exported.content)
        assert parsed["id"] == str(conv.id)
        assert parsed["title"] == "JSON Thread"
        assert parsed["model"] == "gemma4:e2b"
        assert parsed["is_pinned"] is False
        assert len(parsed["messages"]) == 1
        assert parsed["messages"][0]["sequence"] == 1
        assert parsed["messages"][0]["role"] == "user"
        assert parsed["messages"][0]["content"] == "Hello JSON"
        assert parsed["messages"][0]["token_usage"] == {"prompt_tokens": 10}
        assert parsed["messages"][0]["attachments"] == []

    async def test_export_markdown_and_json_include_message_attachments(self) -> None:
        """Exports render attachment metadata in both Markdown and JSON formats."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="Multimodal Export")
        img_att = Attachment(
            id=uuid.uuid4(),
            user_id=user_id,
            conversation_id=conv.id,
            kind="image",
            filename="arch.png",
            mime_type="image/png",
            size_bytes=2048,
            storage_key=f"{user_id}/arch.png",
            width=800,
            height=600,
            created_at=datetime(2026, 12, 1, 10, 0, 0, tzinfo=UTC),
        )
        pdf_att = Attachment(
            id=uuid.uuid4(),
            user_id=user_id,
            conversation_id=conv.id,
            kind="pdf",
            filename="spec.pdf",
            mime_type="application/pdf",
            size_bytes=4096,
            storage_key=f"{user_id}/spec.pdf",
            page_count=5,
            extracted_text="Section 1",
            created_at=datetime(2026, 12, 1, 10, 0, 1, tzinfo=UTC),
        )
        msg = _make_message(conv.id, sequence=1, role="user", content="See attached files.")
        msg.attachments = [img_att, pdf_att]

        conv_repo = AsyncMock()
        conv_repo.get_by_id_for_user.return_value = conv
        conv_repo.list_ordered_messages_for_export.return_value = [msg]
        service = ExportService(conv_repo)

        md_export = await service.export_conversation(user_id, conv.id, "md")
        assert "**Attachments:**" in md_export.content
        assert "`arch.png` (image, 2048 bytes, 800x600)" in md_export.content
        assert "`spec.pdf` (pdf, 4096 bytes, 5 pages)" in md_export.content

        json_export = await service.export_conversation(user_id, conv.id, "json")
        parsed = json.loads(json_export.content)
        atts = parsed["messages"][0]["attachments"]
        assert len(atts) == 2
        assert atts[0]["filename"] == "arch.png"
        assert atts[0]["kind"] == "image"
        assert atts[1]["filename"] == "spec.pdf"
        assert atts[1]["page_count"] == 5
        assert atts[1]["extracted_char_count"] == len("Section 1")
