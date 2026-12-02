"""Unit tests for ``ChatStreamService`` SSE streaming, tool loop, and abort paths."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any, Literal
from unittest.mock import AsyncMock

from app.core.config import Settings
from app.llm.base import BaseLLMProvider, LLMChunk, LLMMessage, LLMModelInfo, LLMToolCall
from app.models.attachment import Attachment
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import UserSettings
from app.schemas.message import RegenerateRequest, SendMessageRequest
from app.services.chat_stream_service import ChatStreamService


def _make_settings(*, max_tool_iterations: int = 3) -> Settings:
    return Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="chat-stream-unit-test-secret-32-chars",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        MAX_HISTORY_MESSAGES=16,
        MAX_TOOL_ITERATIONS=max_tool_iterations,
    )


def _make_conversation(
    user_id: uuid.UUID,
    *,
    title: str = "New Chat",
    model: str = "gemma4:e2b",
) -> Conversation:
    now = datetime.now(UTC)
    return Conversation(
        id=uuid.uuid4(),
        user_id=user_id,
        title=title,
        model=model,
        is_pinned=False,
        created_at=now,
        updated_at=now,
    )


def _make_user_settings(
    user_id: uuid.UUID,
    *,
    default_model: str = "gemma4:e2b",
    system_prompt: str | None = None,
    enable_thinking: bool = False,
) -> UserSettings:
    return UserSettings(
        id=uuid.uuid4(),
        user_id=user_id,
        theme_mode="dark",
        default_model=default_model,
        system_prompt=system_prompt,
        temperature=0.7,
        stream_responses=True,
        enable_thinking=enable_thinking,
        updated_at=datetime.now(UTC),
    )


def _parse_sse_frames(frames: list[str]) -> list[tuple[str, dict[str, Any]]]:
    parsed: list[tuple[str, dict[str, Any]]] = []
    for frame in frames:
        lines = [line for line in frame.strip().splitlines() if line]
        assert len(lines) == 2
        assert lines[0].startswith("event: ") and lines[1].startswith("data: ")
        parsed.append((lines[0][7:], json.loads(lines[1][6:])))
    return parsed


class _ScriptedProvider(BaseLLMProvider):
    """Test ``BaseLLMProvider`` replaying scripted per-call chunk sequences."""

    def __init__(self, scripts: list[list[LLMChunk]]) -> None:
        self._scripts = list(scripts)
        self.calls: list[dict[str, Any]] = []
        self.closed_count = 0

    @property
    def provider_name(self) -> Literal["ollama", "mock"]:
        return "mock"

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(name="gemma4:e2b", available=True)]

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
        call_idx = len(self.calls)
        self.calls.append({"messages": list(messages), "model": model, "tools": tools})
        script = self._scripts[min(call_idx, len(self._scripts) - 1)]
        provider_self = self

        async def _gen() -> AsyncIterator[LLMChunk]:
            try:
                for chunk in script:
                    await asyncio.sleep(0)
                    yield chunk
            finally:
                provider_self.closed_count += 1

        return _gen()


def _make_service_mocks(
    *,
    user_id: uuid.UUID,
    conversation: Conversation,
    user_settings: UserSettings | None,
    existing_messages: list[Message] | None = None,
) -> tuple[AsyncMock, AsyncMock, AsyncMock, AsyncMock, list[Message]]:
    stored: list[Message] = list(existing_messages or [])

    conv_repo = AsyncMock()
    conv_repo.get_by_id_for_user = AsyncMock(return_value=conversation)
    conv_repo.update_for_user = AsyncMock(
        side_effect=lambda cid, uid, updates: (
            setattr(conversation, "title", updates["title"]) or conversation
            if "title" in updates
            else conversation
        )
    )

    settings_repo = AsyncMock()
    settings_repo.get_by_user_id = AsyncMock(return_value=user_settings)
    settings_repo.create_default_for_user = AsyncMock(return_value=_make_user_settings(user_id))

    msg_repo = AsyncMock()

    async def _create_message(
        conv_id: uuid.UUID,
        *,
        role: str,
        content: str,
        thinking: str | None = None,
        rich_blocks: list[dict[str, Any]] | None = None,
        feedback: str | None = None,
        is_stopped: bool = False,
        token_usage: dict[str, Any] | None = None,
        user_id: uuid.UUID | None = None,
        message_id: uuid.UUID | None = None,
    ) -> Message:
        del user_id
        next_seq = max((m.sequence for m in stored), default=0) + 1
        msg = Message(
            id=message_id or uuid.uuid4(),
            conversation_id=conv_id,
            sequence=next_seq,
            role=role,
            content=content,
            thinking=thinking,
            rich_blocks=rich_blocks,
            feedback=feedback,
            is_stopped=is_stopped,
            token_usage=token_usage,
            created_at=datetime.now(UTC),
        )
        stored.append(msg)
        return msg

    async def _list_recent(
        conv_id: uuid.UUID, *, user_id: uuid.UUID | None = None, limit: int = 16
    ) -> list[Message]:
        del conv_id, user_id
        return [m for m in stored if m.role in ("user", "assistant")][-limit:]

    async def _truncate(
        conv_id: uuid.UUID, min_sequence: int, *, user_id: uuid.UUID | None = None
    ) -> int:
        del conv_id, user_id
        before = len(stored)
        stored[:] = [m for m in stored if m.sequence < min_sequence]
        return before - len(stored)

    msg_repo.create_message = AsyncMock(side_effect=_create_message)
    msg_repo.list_recent_visible_messages = AsyncMock(side_effect=_list_recent)
    msg_repo.truncate_from_sequence = AsyncMock(side_effect=_truncate)
    msg_repo.get_by_id_for_conversation = AsyncMock(
        side_effect=lambda cid, mid, user_id=None: next(
            (m for m in stored if m.id == mid),
            None,
        )
    )
    msg_repo.get_preceding_user_message = AsyncMock(
        side_effect=lambda cid, seq, user_id=None: next(
            (m for m in reversed(stored) if m.role == "user" and m.sequence < seq),
            None,
        )
    )
    return conv_repo, msg_repo, settings_repo, AsyncMock(), stored


class TestChatStreamService:
    """Unit tests covering SSE ordering, tool bounds, abort, regenerate_stream, and charts."""

    async def test_ordered_sse_event_stream_with_tools_and_thinking(self) -> None:
        """SSE emits meta -> thinking -> tool_call -> tool_result -> rich_block -> token -> done."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="New Chat", model="conv-model")
        settings = _make_user_settings(user_id, system_prompt="Be concise.", enable_thinking=True)
        conv_repo, msg_repo, settings_repo, commit_mock, stored = _make_service_mocks(
            user_id=user_id, conversation=conv, user_settings=settings
        )
        chart_args = {
            "chart_type": "bar",
            "title": "Latency",
            "x_key": "month",
            "series": [{"key": "ms", "label": "MS", "color": "#1976d2"}],
            "data": [{"month": "Jan", "ms": 42}],
        }
        provider = _ScriptedProvider(
            [
                [
                    LLMChunk(kind="thinking", delta="Thinking..."),
                    LLMChunk(
                        kind="tool_call",
                        tool_call=LLMToolCall(
                            id="call_1", name="render_chart", arguments=chart_args
                        ),
                    ),
                    LLMChunk(kind="done", prompt_tokens=15, eval_tokens=5),
                ],
                [
                    LLMChunk(kind="token", delta="Here is "),
                    LLMChunk(kind="token", delta="the chart."),
                    LLMChunk(kind="done", prompt_tokens=30, eval_tokens=10),
                ],
            ]
        )
        service = ChatStreamService(
            conversation_repo=conv_repo,
            message_repo=msg_repo,
            settings_repo=settings_repo,
            llm_provider=provider,
            app_settings=_make_settings(),
            commit=commit_mock,
        )
        frames = [
            f
            async for f in service.send_message_stream(
                user_id, conv.id, SendMessageRequest(content="  Show   monthly   latency  chart  ")
            )
        ]
        events = _parse_sse_frames(frames)
        assert [name for name, _ in events] == [
            "meta",
            "thinking",
            "tool_call",
            "tool_result",
            "rich_block",
            "token",
            "token",
            "choices",
            "done",
        ]
        meta, done = events[0][1], events[-1][1]
        assert meta["conversation_title"] == "Show monthly latency chart"
        assert meta["model"] == "conv-model"
        assert done["message_id"] == meta["assistant_message_id"]
        assert done["usage"]["eval_tokens"] == 15
        assert provider.calls[0]["messages"][0].role == "system"
        assert str(stored[-1].id) == meta["assistant_message_id"]
        assert [b["type"] for b in (stored[-1].rich_blocks or [])] == ["chart", "choices"]

    async def test_max_tool_iterations_cap_stops_runaway_loop(self) -> None:
        """Tool execution stops at ``MAX_TOOL_ITERATIONS = 3`` if LLM keeps calling tools."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="Loop Test")
        conv_repo, msg_repo, settings_repo, commit_mock, _stored = _make_service_mocks(
            user_id=user_id, conversation=conv, user_settings=_make_user_settings(user_id)
        )
        infinite_tool_script = [
            LLMChunk(
                kind="tool_call",
                tool_call=LLMToolCall(
                    id="call_loop",
                    name="present_choices",
                    arguments={"items": [{"id": "c1", "label": "Retry", "prompt": "Try again"}]},
                ),
            ),
            LLMChunk(kind="done", prompt_tokens=10, eval_tokens=4),
        ]
        provider = _ScriptedProvider([infinite_tool_script])
        service = ChatStreamService(
            conversation_repo=conv_repo,
            message_repo=msg_repo,
            settings_repo=settings_repo,
            llm_provider=provider,
            app_settings=_make_settings(max_tool_iterations=3),
            commit=commit_mock,
        )
        frames = [
            f
            async for f in service.send_message_stream(
                user_id, conv.id, SendMessageRequest(content="Loop forever")
            )
        ]
        events = _parse_sse_frames(frames)
        assert len([e for e in events if e[0] == "tool_call"]) == 3
        assert len(provider.calls) == 4 and provider.calls[3]["tools"] is None
        assert events[-1][0] == "done"

    async def test_client_abort_partial_empty_and_during_tools(self) -> None:
        """Disconnect mid-stream, immediately, or before tools sets ``is_stopped=True``."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="Abort Test")
        settings = _make_user_settings(user_id)

        # Case 1: Partial tokens before disconnect
        c1, m1, s1, cm1, stored1 = _make_service_mocks(
            user_id=user_id, conversation=conv, user_settings=settings
        )
        p1 = _ScriptedProvider(
            [
                [
                    LLMChunk(kind="token", delta="Part 1 "),
                    LLMChunk(kind="token", delta="Part 2 "),
                    LLMChunk(kind="done"),
                ]
            ]
        )
        svc1 = ChatStreamService(
            conversation_repo=c1,
            message_repo=m1,
            settings_repo=s1,
            llm_provider=p1,
            app_settings=_make_settings(),
            commit=cm1,
        )
        checks = iter([False, False, True])
        ev1 = _parse_sse_frames(
            [
                f
                async for f in svc1.send_message_stream(
                    user_id,
                    conv.id,
                    SendMessageRequest(content="Abort"),
                    is_disconnected=AsyncMock(side_effect=lambda: next(checks, True)),
                )
            ]
        )
        assert [n for n, _ in ev1] == ["meta", "token", "done"]
        assert stored1[-1].is_stopped is True and stored1[-1].content == "Part 1 "
        assert p1.closed_count == 1

        # Case 2: Immediate disconnect (empty content)
        c2, m2, s2, cm2, stored2 = _make_service_mocks(
            user_id=user_id, conversation=conv, user_settings=settings
        )
        svc2 = ChatStreamService(
            conversation_repo=c2,
            message_repo=m2,
            settings_repo=s2,
            llm_provider=p1,
            app_settings=_make_settings(),
            commit=cm2,
        )
        ev2 = _parse_sse_frames(
            [
                f
                async for f in svc2.send_message_stream(
                    user_id,
                    conv.id,
                    SendMessageRequest(content="Empty abort"),
                    is_disconnected=AsyncMock(return_value=True),
                )
            ]
        )
        assert [n for n, _ in ev2] == ["meta", "done"]
        assert stored2[-1].is_stopped is True and stored2[-1].content == ""

        # Case 3: Disconnect right before tool execution loop
        c3, m3, s3, cm3, stored3 = _make_service_mocks(
            user_id=user_id, conversation=conv, user_settings=settings
        )
        p3 = _ScriptedProvider(
            [
                [
                    LLMChunk(
                        kind="tool_call",
                        tool_call=LLMToolCall(
                            id="t1",
                            name="present_choices",
                            arguments={"items": [{"id": "c1", "label": "A", "prompt": "B"}]},
                        ),
                    ),
                    LLMChunk(kind="done"),
                ]
            ]
        )
        svc3 = ChatStreamService(
            conversation_repo=c3,
            message_repo=m3,
            settings_repo=s3,
            llm_provider=p3,
            app_settings=_make_settings(),
            commit=cm3,
        )
        tool_checks = iter([False, False, False, True])
        ev3 = _parse_sse_frames(
            [
                f
                async for f in svc3.send_message_stream(
                    user_id,
                    conv.id,
                    SendMessageRequest(content="Tool abort"),
                    is_disconnected=AsyncMock(side_effect=lambda: next(tool_checks, True)),
                )
            ]
        )
        assert ev3[-1][0] == "done" and ev3[-1][1]["is_stopped"] is True
        assert stored3[-1].is_stopped is True

    async def test_fenced_chart_extraction_unsafe_images_and_regenerate_stream(self) -> None:
        """Extracts fenced charts, strips unsafe image URLs, and runs ``regenerate_stream``."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="Existing Title")
        c, m, s, cm, stored = _make_service_mocks(
            user_id=user_id, conversation=conv, user_settings=None
        )
        chart_json = json.dumps(
            {
                "chart_type": "line",
                "title": "Throughput",
                "x_key": "t",
                "series": [{"key": "v", "label": "RPS"}],
                "data": [{"t": "10s", "v": 100}],
            }
        )
        md = (
            "Summary ![ok](https://cdn.example.com/a.png) ![bad](javascript:alert(1)) "
            f"\n\n```chart\n{chart_json}\n```\n"
        )
        provider = _ScriptedProvider(
            [
                [LLMChunk(kind="token", delta=md), LLMChunk(kind="done")],
                [LLMChunk(kind="token", delta="Regenerated stream"), LLMChunk(kind="done")],
            ]
        )
        service = ChatStreamService(
            conversation_repo=c,
            message_repo=m,
            settings_repo=s,
            llm_provider=provider,
            app_settings=_make_settings(),
            commit=cm,
        )
        ev1 = _parse_sse_frames(
            [
                f
                async for f in service.send_message_stream(
                    user_id, conv.id, SendMessageRequest(content="Chart please")
                )
            ]
        )
        assert ev1[0][1]["conversation_title"] == "Existing Title"
        assert "rich_block" in [n for n, _ in ev1]
        first_asst = stored[-1]
        assert "javascript:alert" not in first_asst.content
        assert [b["type"] for b in (first_asst.rich_blocks or [])] == ["chart", "choices"]
        s.create_default_for_user.assert_awaited_once()

        regen_ev = _parse_sse_frames(
            [
                f
                async for f in service.regenerate_stream(
                    user_id, conv.id, first_asst.id, RegenerateRequest(model="mock-fast")
                )
            ]
        )
        assert regen_ev[0][0] == "meta" and regen_ev[0][1]["model"] == "mock-fast"
        assert regen_ev[-1][0] == "done"
        assert stored[-1].content == "Regenerated stream"

    async def test_multimodal_attachments_auto_title_edit_and_sync_cleanup(self) -> None:
        """Attachment-only send auto-titles, passes vision/PDFs, and cleans stale files."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="New Chat")
        settings = _make_user_settings(user_id)
        c, m, s, cm, stored = _make_service_mocks(
            user_id=user_id, conversation=conv, user_settings=settings
        )

        img_att = Attachment(
            id=uuid.uuid4(),
            user_id=user_id,
            kind="image",
            filename="diagram.png",
            mime_type="image/png",
            size_bytes=512,
            storage_key=f"{user_id}/diagram.png",
            created_at=datetime.now(UTC),
        )
        pdf_att = Attachment(
            id=uuid.uuid4(),
            user_id=user_id,
            kind="pdf",
            filename="notes.pdf",
            mime_type="application/pdf",
            size_bytes=1024,
            storage_key=f"{user_id}/notes.pdf",
            page_count=2,
            extracted_text="Important architecture notes.",
            created_at=datetime.now(UTC),
        )
        att_map = {img_att.id: img_att, pdf_att.id: pdf_att}

        att_service = AsyncMock()
        att_service.validate_and_prepare_for_send = AsyncMock(
            side_effect=lambda uid, ids, **kwargs: [att_map[i] for i in ids]
        )

        async def _link(
            uid: uuid.UUID,
            cid: uuid.UUID,
            mid: uuid.UUID,
            ids: list[uuid.UUID],
        ) -> None:
            del uid, cid
            target_msg = next(msg for msg in stored if msg.id == mid)
            target_msg.attachments = [att_map[i] for i in ids]

        att_service.link_to_message = AsyncMock(side_effect=_link)
        att_service.prepare_for_truncation = AsyncMock(return_value=[f"{user_id}/stale.pdf"])
        att_service.encode_image_for_vision = lambda att: f"b64:{att.filename}"
        deleted_keys: list[str] = []
        att_service.delete_storage_files = deleted_keys.extend

        provider = _ScriptedProvider(
            [
                [LLMChunk(kind="token", delta="Analyzed image and PDF."), LLMChunk(kind="done")],
                [LLMChunk(kind="token", delta="Edited reply."), LLMChunk(kind="done")],
            ]
        )
        service = ChatStreamService(
            conversation_repo=c,
            message_repo=m,
            settings_repo=s,
            llm_provider=provider,
            app_settings=_make_settings(),
            commit=cm,
            attachment_service=att_service,
        )

        # Attachment-only SSE turn derives title and passes images + PDF text to LLM.
        ev = _parse_sse_frames(
            [
                f
                async for f in service.send_message_stream(
                    user_id,
                    conv.id,
                    SendMessageRequest(content="", attachment_ids=[img_att.id, pdf_att.id]),
                )
            ]
        )
        assert ev[0][1]["conversation_title"] == "Image: diagram.png (+1)"
        llm_user_msg = provider.calls[0]["messages"][0]
        assert llm_user_msg.images == ["b64:diagram.png"]
        assert "[Attached PDF: notes.pdf (2 pages)]" in llm_user_msg.content
        assert "Important architecture notes." in llm_user_msg.content

        # Sync edit-and-resend retaining img_att cleans stale_keys only after commit.
        first_user_msg_id = stored[0].id
        sync_res = await service.send_message(
            user_id,
            conv.id,
            SendMessageRequest(
                content="Focus on the diagram",
                edit_message_id=first_user_msg_id,
                attachment_ids=[img_att.id],
            ),
        )
        assert sync_res.assistant_message.content == "Edited reply."
        assert len(sync_res.user_message.attachments) == 1
        assert sync_res.user_message.attachments[0].filename == "diagram.png"
        assert deleted_keys == [f"{user_id}/stale.pdf"]

    async def test_ollama_missing_chart_triggers_single_tool_recovery_pass(self) -> None:
        """Recover missing ``render_chart`` call when Ollama promises a chart."""
        user_id = uuid.uuid4()
        conv = _make_conversation(user_id, title="New Chat", model="gemma4:e2b")
        settings = _make_user_settings(user_id, enable_thinking=True)
        conv_repo, msg_repo, settings_repo, commit_mock, stored = _make_service_mocks(
            user_id=user_id, conversation=conv, user_settings=settings
        )

        class _OllamaStubProvider(_ScriptedProvider):
            @property
            def provider_name(self) -> Literal["ollama", "mock"]:
                return "ollama"

        provider = _OllamaStubProvider(
            [
                [
                    LLMChunk(
                        kind="token",
                        delta="Here is a chart summarizing the core trade-offs:\n\n",
                    ),
                    LLMChunk(kind="done", prompt_tokens=40, eval_tokens=15),
                ],
                [
                    LLMChunk(
                        kind="tool_call",
                        tool_call=LLMToolCall(
                            id="call_recover",
                            name="render_chart",
                            arguments={
                                "chart_type": "bar",
                                "title": "Monolith vs Microservices",
                                "x_key": "Metric",
                                "data": [
                                    {
                                        "x_key": "Speed",
                                        "series": [
                                            {"key": "Monolith", "label": "Monolith"},
                                            {"key": "Microservices", "label": "Microservices"},
                                        ],
                                        "data": [9, 4],
                                    }
                                ],
                            },
                        ),
                    ),
                    LLMChunk(kind="done", prompt_tokens=60, eval_tokens=20),
                ],
            ]
        )
        service = ChatStreamService(
            conversation_repo=conv_repo,
            message_repo=msg_repo,
            settings_repo=settings_repo,
            llm_provider=provider,
            app_settings=_make_settings(),
            commit=commit_mock,
        )

        events = _parse_sse_frames(
            [
                f
                async for f in service.send_message_stream(
                    user_id,
                    conv.id,
                    SendMessageRequest(
                        content="Compare monolith vs microservices and explain by using charts"
                    ),
                )
            ]
        )
        event_names = [name for name, _ in events]
        assert "rich_block" in event_names
        assert [b["type"] for b in (stored[-1].rich_blocks or [])] == ["chart", "choices"]
        assert len(provider.calls) == 2
