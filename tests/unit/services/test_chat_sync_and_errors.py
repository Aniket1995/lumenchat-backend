"""Unit tests for sync send/regenerate, edit truncation, precedence, and errors."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings
from app.core.exceptions import LLMProviderError, NotFoundError, ValidationError
from app.llm.base import BaseLLMProvider, LLMChunk, LLMMessage, LLMModelInfo
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import UserSettings
from app.schemas.message import RegenerateRequest, SendMessageRequest
from app.services.chat_stream_service import ChatStreamService


def _settings() -> Settings:
    return Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="chat-sync-unit-test-secret-32-chars",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
    )


class _ScriptedSyncProvider(BaseLLMProvider):
    def __init__(self, scripts: list[list[LLMChunk]]) -> None:
        self._scripts = scripts
        self.models_called: list[str] = []

    @property
    def provider_name(self) -> Literal["ollama", "mock"]:
        return "mock"

    async def list_models(self) -> list[LLMModelInfo]:
        return []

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
        del messages, temperature, enable_thinking, tools, num_ctx
        script = self._scripts[len(self.models_called)]
        self.models_called.append(model)
        for chunk in script:
            yield chunk


class _RaisingProvider(BaseLLMProvider):
    def __init__(self, initial_chunks: list[LLMChunk], error: LLMProviderError) -> None:
        self._initial = initial_chunks
        self._error = error

    @property
    def provider_name(self) -> Literal["ollama", "mock"]:
        return "mock"

    async def list_models(self) -> list[LLMModelInfo]:
        return []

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
        del messages, model, temperature, enable_thinking, tools, num_ctx
        for chunk in self._initial:
            yield chunk
        raise self._error


async def test_sync_send_regenerate_edit_and_model_precedence() -> None:
    """Sync send/regenerate match SSE output, enforce precedence, and truncate sequences."""
    user_id = uuid.uuid4()
    now = datetime.now(UTC)
    conv = Conversation(
        id=uuid.uuid4(),
        user_id=user_id,
        title="New Chat",
        model="conv-default",
        is_pinned=False,
        created_at=now,
        updated_at=now,
    )
    user_settings = UserSettings(
        id=uuid.uuid4(),
        user_id=user_id,
        theme_mode="dark",
        default_model="settings-default",
        system_prompt=None,
        temperature=0.7,
        stream_responses=True,
        enable_thinking=False,
        updated_at=now,
    )
    u1 = Message(
        id=uuid.uuid4(),
        conversation_id=conv.id,
        sequence=1,
        role="user",
        content="Old prompt",
        created_at=now,
    )
    a1 = Message(
        id=uuid.uuid4(),
        conversation_id=conv.id,
        sequence=2,
        role="assistant",
        content="Old reply",
        created_at=now,
    )
    stored: list[Message] = [u1, a1]

    conv_repo = AsyncMock()
    conv_repo.get_by_id_for_user = AsyncMock(return_value=conv)
    conv_repo.update_for_user = AsyncMock(
        side_effect=lambda cid, uid, updates: setattr(conv, "title", updates["title"]) or conv
    )
    settings_repo = AsyncMock()
    settings_repo.get_by_user_id = AsyncMock(return_value=user_settings)
    msg_repo = AsyncMock()

    async def _create_msg(conv_id: uuid.UUID, **kwargs: Any) -> Message:
        msg = Message(
            id=kwargs.get("message_id") or uuid.uuid4(),
            conversation_id=conv_id,
            sequence=max((m.sequence for m in stored), default=0) + 1,
            role=kwargs["role"],
            content=kwargs["content"],
            rich_blocks=kwargs.get("rich_blocks"),
            is_stopped=kwargs.get("is_stopped", False),
            token_usage=kwargs.get("token_usage"),
            created_at=datetime.now(UTC),
        )
        stored.append(msg)
        return msg

    msg_repo.create_message = AsyncMock(side_effect=_create_msg)
    msg_repo.list_recent_visible_messages = AsyncMock(side_effect=lambda *a, **kw: list(stored))
    msg_repo.truncate_from_sequence = AsyncMock(
        side_effect=lambda cid, min_seq, user_id=None: (
            stored.__setitem__(slice(None), [m for m in stored if m.sequence < min_seq]) or 0
        )
    )
    msg_repo.get_by_id_for_conversation = AsyncMock(
        side_effect=lambda cid, mid, user_id=None: next((m for m in stored if m.id == mid), None)
    )
    msg_repo.get_preceding_user_message = AsyncMock(
        side_effect=lambda cid, seq, user_id=None: next(
            (m for m in reversed(stored) if m.role == "user" and m.sequence < seq), None
        )
    )

    provider = _ScriptedSyncProvider(
        [
            [
                LLMChunk(kind="token", delta="Edited reply"),
                LLMChunk(kind="done", prompt_tokens=10, eval_tokens=5),
            ],
            [
                LLMChunk(kind="token", delta="Regenerated reply"),
                LLMChunk(kind="done", prompt_tokens=11, eval_tokens=6),
            ],
        ]
    )
    service = ChatStreamService(
        conversation_repo=conv_repo,
        message_repo=msg_repo,
        settings_repo=settings_repo,
        llm_provider=provider,
        app_settings=_settings(),
        commit=AsyncMock(),
    )

    edit_resp = await service.send_message(
        user_id,
        conv.id,
        SendMessageRequest(
            content="New edited prompt", model="override-model", edit_message_id=u1.id
        ),
    )
    assert edit_resp.conversation_title == "New edited prompt"
    assert edit_resp.assistant_message.content == "Edited reply"
    assert edit_resp.assistant_message.rich_blocks is not None
    assert edit_resp.assistant_message.rich_blocks[0]["type"] == "choices"
    assert provider.models_called[0] == "override-model"
    assert len(stored) == 2

    regen_resp = await service.regenerate_message(
        user_id, conv.id, edit_resp.assistant_message.id, RegenerateRequest()
    )
    assert regen_resp.user_message.id == edit_resp.user_message.id
    assert regen_resp.assistant_message.content == "Regenerated reply"
    assert provider.models_called[1] == "conv-default"
    assert len(stored) == 2


async def test_validation_not_found_and_llm_error_mapping() -> None:
    """Covers 404/422 guards for edit/regenerate and timeout vs generic LLM errors."""
    user_id = uuid.uuid4()
    now = datetime.now(UTC)
    conv = Conversation(
        id=uuid.uuid4(),
        user_id=user_id,
        title="Errors",
        model="gemma4:e2b",
        is_pinned=False,
        created_at=now,
        updated_at=now,
    )
    user_settings = UserSettings(
        id=uuid.uuid4(),
        user_id=user_id,
        theme_mode="dark",
        default_model="gemma4:e2b",
        temperature=0.7,
        stream_responses=True,
        enable_thinking=False,
        updated_at=now,
    )
    u1 = Message(
        id=uuid.uuid4(),
        conversation_id=conv.id,
        sequence=1,
        role="user",
        content="Hi",
        created_at=now,
    )
    a1 = Message(
        id=uuid.uuid4(),
        conversation_id=conv.id,
        sequence=2,
        role="assistant",
        content="Hello",
        created_at=now,
    )
    a_orphan = Message(
        id=uuid.uuid4(),
        conversation_id=conv.id,
        sequence=1,
        role="assistant",
        content="Orphan",
        created_at=now,
    )

    conv_repo = AsyncMock()
    conv_repo.get_by_id_for_user = AsyncMock(return_value=conv)
    settings_repo = AsyncMock()
    settings_repo.get_by_user_id = AsyncMock(return_value=user_settings)
    msg_repo = AsyncMock()
    msg_repo.create_message = AsyncMock(return_value=u1)
    msg_repo.list_recent_visible_messages = AsyncMock(return_value=[u1])
    msg_repo.get_by_id_for_conversation = AsyncMock(return_value=None)
    msg_repo.get_preceding_user_message = AsyncMock(return_value=None)

    service = ChatStreamService(
        conversation_repo=conv_repo,
        message_repo=msg_repo,
        settings_repo=settings_repo,
        llm_provider=_ScriptedSyncProvider([]),
        app_settings=_settings(),
        commit=AsyncMock(),
    )

    with pytest.raises(NotFoundError):
        await service.prepare_send_turn(
            user_id, conv.id, SendMessageRequest(content="Edit", edit_message_id=uuid.uuid4())
        )

    msg_repo.get_by_id_for_conversation = AsyncMock(return_value=a1)
    with pytest.raises(ValidationError):
        await service.prepare_send_turn(
            user_id, conv.id, SendMessageRequest(content="Edit", edit_message_id=a1.id)
        )

    msg_repo.get_by_id_for_conversation = AsyncMock(return_value=None)
    with pytest.raises(NotFoundError):
        await service.prepare_regenerate_turn(user_id, conv.id, uuid.uuid4(), RegenerateRequest())

    msg_repo.get_by_id_for_conversation = AsyncMock(return_value=u1)
    with pytest.raises(ValidationError):
        await service.prepare_regenerate_turn(user_id, conv.id, u1.id, RegenerateRequest())

    msg_repo.get_by_id_for_conversation = AsyncMock(return_value=a_orphan)
    with pytest.raises(ValidationError):
        await service.prepare_regenerate_turn(user_id, conv.id, a_orphan.id, RegenerateRequest())

    conv_repo.get_by_id_for_user = AsyncMock(return_value=None)
    with pytest.raises(NotFoundError):
        await service.send_message(user_id, uuid.uuid4(), SendMessageRequest(content="Hi"))

    conv_repo.get_by_id_for_user = AsyncMock(return_value=conv)
    timeout_svc = ChatStreamService(
        conversation_repo=conv_repo,
        message_repo=msg_repo,
        settings_repo=settings_repo,
        llm_provider=_RaisingProvider(
            [LLMChunk(kind="token", delta="Partial")], LLMProviderError("Ollama request timed out")
        ),
        app_settings=_settings(),
        commit=AsyncMock(),
    )
    timeout_frames = [
        f
        async for f in timeout_svc.send_message_stream(
            user_id, conv.id, SendMessageRequest(content="T")
        )
    ]
    assert '"LLM_TIMEOUT"' in timeout_frames[-1]

    err_svc = ChatStreamService(
        conversation_repo=conv_repo,
        message_repo=msg_repo,
        settings_repo=settings_repo,
        llm_provider=_RaisingProvider([], LLMProviderError("Connection refused")),
        app_settings=_settings(),
        commit=AsyncMock(),
    )
    err_frames = [
        f
        async for f in err_svc.send_message_stream(
            user_id, conv.id, SendMessageRequest(content="E")
        )
    ]
    assert '"LLM_ERROR"' in err_frames[-1]

    with pytest.raises(LLMProviderError):
        await err_svc.send_message(user_id, conv.id, SendMessageRequest(content="Fail sync"))


async def test_cancelled_error_mid_stream_shields_abort_persistence() -> None:
    """Abrupt ``asyncio.CancelledError`` closes stream and persists ``is_stopped=True``."""
    user_id = uuid.uuid4()
    now = datetime.now(UTC)
    conv = Conversation(
        id=uuid.uuid4(),
        user_id=user_id,
        title="Cancel Test",
        model="gemma4:e2b",
        is_pinned=False,
        created_at=now,
        updated_at=now,
    )
    user_settings = UserSettings(
        id=uuid.uuid4(),
        user_id=user_id,
        theme_mode="dark",
        default_model="gemma4:e2b",
        temperature=0.7,
        stream_responses=True,
        enable_thinking=False,
        updated_at=now,
    )
    stored: list[Message] = []
    conv_repo = AsyncMock()
    conv_repo.get_by_id_for_user = AsyncMock(return_value=conv)
    settings_repo = AsyncMock()
    settings_repo.get_by_user_id = AsyncMock(return_value=user_settings)
    msg_repo = AsyncMock()

    async def _create_msg(conv_id: uuid.UUID, **kwargs: Any) -> Message:
        msg = Message(
            id=kwargs.get("message_id") or uuid.uuid4(),
            conversation_id=conv_id,
            sequence=len(stored) + 1,
            role=kwargs["role"],
            content=kwargs["content"],
            is_stopped=kwargs.get("is_stopped", False),
            created_at=datetime.now(UTC),
        )
        stored.append(msg)
        return msg

    msg_repo.create_message = AsyncMock(side_effect=_create_msg)
    msg_repo.list_recent_visible_messages = AsyncMock(side_effect=lambda *a, **kw: list(stored))

    class _CancellingProvider(BaseLLMProvider):
        @property
        def provider_name(self) -> Literal["ollama", "mock"]:
            return "mock"

        async def list_models(self) -> list[LLMModelInfo]:
            return []

        def stream_chat(self, **kwargs: Any) -> AsyncIterator[LLMChunk]:
            del kwargs

            async def _gen() -> AsyncIterator[LLMChunk]:
                yield LLMChunk(kind="token", delta="Before cancel")
                raise asyncio.CancelledError

            return _gen()

    service = ChatStreamService(
        conversation_repo=conv_repo,
        message_repo=msg_repo,
        settings_repo=settings_repo,
        llm_provider=_CancellingProvider(),
        app_settings=_settings(),
        commit=AsyncMock(),
    )
    gen = service.send_message_stream(user_id, conv.id, SendMessageRequest(content="Cancel"))
    assert (await gen.__anext__()).startswith("event: meta")
    assert (await gen.__anext__()).startswith("event: token")
    with pytest.raises(asyncio.CancelledError):
        await gen.__anext__()
    assert stored[-1].is_stopped is True and stored[-1].content == "Before cancel"
