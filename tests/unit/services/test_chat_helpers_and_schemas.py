"""Unit tests for chat request DTOs and pure ``chat_helpers`` functions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.models.message import Message
from app.schemas.message import RegenerateRequest, SendMessageRequest
from app.schemas.rich_block import ChoiceItem, ChoicesBlock, ChoicesPayload
from app.services.chat_helpers import (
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
