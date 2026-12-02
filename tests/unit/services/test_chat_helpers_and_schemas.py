"""Unit tests for chat request DTOs and pure ``chat_helpers`` functions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.models.attachment import Attachment
from app.models.message import Message
from app.schemas.message import RegenerateRequest, SendMessageRequest
from app.schemas.rich_block import ChoiceItem, ChoicesBlock, ChoicesPayload
from app.services.chat_helpers import (
    ATTACHMENT_FALLBACK_PROMPT,
    TurnAccumulator,
    build_llm_history,
    compute_token_usage,
    derive_conversation_title,
    finalize_assistant_output,
    resolve_effective_model,
)


def test_send_and_regenerate_request_validation() -> None:
    """Blank content raises ValidationError; blank model normalizes to None."""
    valid = SendMessageRequest(content="  Hello world  ", model="   ")
    assert valid.content == "Hello world"
    assert valid.model is None

    with pytest.raises(PydanticValidationError):
        SendMessageRequest(content="   \n\t  ")

    regen = RegenerateRequest(model="  ")
    assert regen.model is None
    assert RegenerateRequest(model="mock-fast").model == "mock-fast"


def test_derive_conversation_title_collapses_whitespace_and_truncates() -> None:
    """Auto-title collapses whitespace and caps length at <= 60 characters."""
    assert derive_conversation_title("  Explain\n\tPostgreSQL  indexing  ") == (
        "Explain PostgreSQL indexing"
    )
    assert derive_conversation_title("   ") == "New Chat"
    long_prompt = "Explain " + "architecture " * 10
    derived = derive_conversation_title(long_prompt)
    assert len(derived) <= 60
    assert derived.endswith("...")


def test_resolve_effective_model_and_history_builder() -> None:
    """Model precedence falls back cleanly and system prompt prepends history."""
    assert (
        resolve_effective_model(
            request_model="req",
            conversation_model="conv",
            settings_default_model="usr",
            app_default_model="app",
        )
        == "req"
    )
    assert (
        resolve_effective_model(
            request_model=None,
            conversation_model="  ",
            settings_default_model=None,
            app_default_model="gemma4:e2b",
        )
        == "gemma4:e2b"
    )

    conv_id = uuid.uuid4()
    msgs = [
        Message(
            id=uuid.uuid4(),
            conversation_id=conv_id,
            sequence=1,
            role="user",
            content="Hi",
            created_at=datetime.now(UTC),
        ),
        Message(
            id=uuid.uuid4(),
            conversation_id=conv_id,
            sequence=2,
            role="assistant",
            content="Hello",
            created_at=datetime.now(UTC),
        ),
    ]
    history = build_llm_history(msgs, system_prompt="  Be brief.  ")
    assert [(m.role, m.content) for m in history] == [
        ("system", "Be brief."),
        ("user", "Hi"),
        ("assistant", "Hello"),
    ]


def test_compute_token_usage_and_stopped_explicit_choices() -> None:
    """Stopped turn preserves explicit choices while skipping fallback fabrication."""
    usage = compute_token_usage(
        prompt_tokens=10,
        eval_tokens=25,
        started_at=10.0,
        first_chunk_at=10.2,
        finished_at=10.5,
        cache_status="hit",
    )
    assert usage.ttft_ms == 200
    assert usage.tokens_per_sec == 50.0
    assert usage.cache_status == "hit"

    explicit = ChoicesBlock(
        payload=ChoicesPayload(items=[ChoiceItem(id="c1", label="Continue", prompt="Go on")])
    )
    acc = TurnAccumulator(content_parts=["Partial"], explicit_choices=explicit)
    finalized = finalize_assistant_output(acc, user_prompt="Prompt", is_stopped=True)
    assert finalized.choices_block == explicit
    assert finalized.rich_blocks_json is not None
    assert [b["type"] for b in finalized.rich_blocks_json] == ["choices"]


def _make_attachment(
    *,
    kind: str,
    filename: str,
    page_count: int | None = None,
    extracted_text: str | None = None,
) -> Attachment:
    """Construct an in-memory ``Attachment`` ORM instance for helper unit tests."""
    return Attachment(
        id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        kind=kind,
        filename=filename,
        mime_type="image/png" if kind == "image" else "application/pdf",
        size_bytes=128,
        storage_key=f"u/{uuid.uuid4()}.bin",
        page_count=page_count,
        extracted_text=extracted_text,
        created_at=datetime.now(UTC),
    )


def test_derive_conversation_title_falls_back_to_attachments() -> None:
    """Attachment-only turns derive concise titles from attached filenames."""
    img = _make_attachment(kind="image", filename="diagram.png")
    pdf = _make_attachment(kind="pdf", filename="quarterly_report.pdf", page_count=3)

    assert derive_conversation_title("", attachments=[img]) == "Image: diagram.png"
    assert derive_conversation_title("   ", attachments=[pdf]) == "PDF: quarterly_report.pdf"
    assert (
        derive_conversation_title("", attachments=[img, pdf])
        == "Image: diagram.png (+1)"
    )
    assert (
        derive_conversation_title("Explain this chart", attachments=[img])
        == "Explain this chart"
    )


def test_build_llm_history_caps_pdf_context_and_vision_turns() -> None:
    """Hydrates PDFs within char budget and encodes only latest N vision turns."""
    conv_id = uuid.uuid4()
    user_1 = Message(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        sequence=1,
        role="user",
        content="Turn 1",
        created_at=datetime.now(UTC),
        attachments=[
            _make_attachment(kind="image", filename="old.png"),
            _make_attachment(
                kind="pdf",
                filename="older.pdf",
                page_count=2,
                extracted_text="O" * 80,
            ),
        ],
    )
    user_2 = Message(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        sequence=2,
        role="user",
        content="",
        created_at=datetime.now(UTC),
        attachments=[
            _make_attachment(kind="image", filename="mid.png"),
            _make_attachment(kind="pdf", filename="scan.pdf", page_count=1, extracted_text=""),
        ],
    )
    user_3 = Message(
        id=uuid.uuid4(),
        conversation_id=conv_id,
        sequence=3,
        role="user",
        content="Turn 3",
        created_at=datetime.now(UTC),
        attachments=[
            _make_attachment(kind="image", filename="new.png"),
            _make_attachment(
                kind="pdf",
                filename="newest.pdf",
                page_count=4,
                extracted_text="N" * 70,
            ),
        ],
    )

    encoded_calls: list[str] = []

    def _encode(att: Attachment) -> str:
        encoded_calls.append(att.filename)
        return f"b64:{att.filename}"

    history = build_llm_history(
        [user_1, user_2, user_3],
        encode_image=_encode,
        max_pdf_context_chars=100,
        max_vision_turns=2,
    )

    assert len(history) == 3
    # Oldest image turn (user_1) must NOT carry base64 images; latest 2 must.
    assert history[0].images is None
    assert history[1].images == ["b64:mid.png"]
    assert history[2].images == ["b64:new.png"]
    assert encoded_calls == ["mid.png", "new.png"]

    # Empty content with attachments gets synthesized fallback instruction.
    assert history[1].content.startswith(ATTACHMENT_FALLBACK_PROMPT)
    assert "(scanned PDF with no selectable text)" in history[1].content

    # Newest PDF gets full 70 chars; older PDF gets capped to remaining 30 chars.
    assert "N" * 70 in history[2].content
    assert "[Attached PDF: older.pdf (2 pages)]" in history[0].content
    assert "O" * 80 not in history[0].content
    assert "...[truncated]" in history[0].content
