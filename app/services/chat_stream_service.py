"""Chat orchestration service for SSE streaming, sync replies, edit, and regenerate.

Coordinates conversation ownership checks, deterministic 0ms auto-titling,
``sequence``-based truncation for Edit & Resend and Regenerate, bounded tool
execution (``MAX_TOOL_ITERATIONS = 3``), typed 9-event SSE framing, and client
disconnect abort persistence (``is_stopped=True``).
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from typing import Literal

from app.core.config import Settings
from app.core.exceptions import LLMProviderError, NotFoundError, ValidationError
from app.events.cache import (
    CacheService,
    conv_messages_cache_key,
    convs_default_cache_key,
)
from app.llm.base import BaseLLMProvider
from app.models.conversation import Conversation
from app.models.message import Message
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.message_repository import MessageRepository
from app.repositories.settings_repository import SettingsRepository
from app.schemas.message import (
    ChatTurnResponse,
    MessageOut,
    RegenerateRequest,
    SendMessageRequest,
)
from app.schemas.settings import SettingsOut
from app.schemas.sse import SSETokenUsage, format_sse_event
from app.services.attachment_service import AttachmentService
from app.services.chat_helpers import (
    FinalizedAssistantPayload,
    PreparedChatTurn,
    TurnAccumulator,
    compute_token_usage,
    finalize_assistant_output,
)
from app.services.chat_turn_runner import (
    DisconnectCheck,
    PersistCallback,
    generate_turn_events,
)
from app.services.chat_turn_setup import (
    assemble_prepared_turn,
    persist_send_user_turn,
    truncate_branch_with_attachments,
)
from app.services.settings_service import SettingsService
from app.services.transaction import CommitCallback, maybe_commit

logger = logging.getLogger(__name__)


class ChatStreamService:
    """Service orchestrating sync and SSE chat turns without FastAPI coupling."""

    def __init__(
        self,
        *,
        conversation_repo: ConversationRepository,
        message_repo: MessageRepository,
        settings_repo: SettingsRepository,
        llm_provider: BaseLLMProvider,
        app_settings: Settings,
        commit: CommitCallback | None = None,
        cache_service: CacheService | None = None,
        attachment_service: AttachmentService | None = None,
    ) -> None:
        """Bind repositories, LLM provider, runtime config, and optional hooks."""
        self._conversation_repo = conversation_repo
        self._message_repo = message_repo
        self._settings_repo = settings_repo
        self._llm_provider = llm_provider
        self._app_settings = app_settings
        self._commit = commit
        self._cache = cache_service
        self._attachment_service = attachment_service

    async def _invalidate_conversation_caches(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> None:
        """Invalidate user conversation-list and message-history caches after writes."""
        if self._cache is None:
            return
        await self._cache.delete(convs_default_cache_key(user_id))
        await self._cache.delete(conv_messages_cache_key(user_id, conversation_id))

    async def _load_conversation_and_settings(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> tuple[Conversation, SettingsOut, Literal["hit", "miss"]]:
        """Verify conversation ownership (404 otherwise) and resolve user settings."""
        conversation = await self._conversation_repo.get_by_id_for_user(
            conversation_id,
            user_id,
        )
        if conversation is None:
            # WHY: Return 404 for missing and foreign threads to prevent ID enumeration.
            raise NotFoundError("Conversation not found")

        settings_out, cache_status = await SettingsService(
            settings_repo=self._settings_repo,
            app_settings=self._app_settings,
            cache_service=self._cache,
        ).get_settings_with_status(user_id)
        return conversation, settings_out, cache_status

    async def _build_prepared_turn(
        self,
        *,
        user_id: uuid.UUID,
        conversation: Conversation,
        conversation_title: str,
        user_settings: SettingsOut,
        cache_status: Literal["hit", "miss"],
        user_message: Message,
        request_model: str | None,
        commit_setup: bool,
        stale_storage_keys: list[str] | None = None,
    ) -> PreparedChatTurn:
        """Delegate bounded multimodal LLM history assembly and setup commit."""
        return await assemble_prepared_turn(
            message_repo=self._message_repo,
            attachment_service=self._attachment_service,
            app_settings=self._app_settings,
            commit=self._commit,
            invalidate_caches=self._invalidate_conversation_caches,
            user_id=user_id,
            conversation=conversation,
            conversation_title=conversation_title,
            user_settings=user_settings,
            cache_status=cache_status,
            user_message=user_message,
            request_model=request_model,
            commit_setup=commit_setup,
            stale_storage_keys=stale_storage_keys or (),
        )

    async def prepare_send_turn(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        payload: SendMessageRequest,
        *,
        commit_setup: bool = False,
    ) -> PreparedChatTurn:
        """Validate send/edit inputs, apply truncation + auto-title, and persist user turn.

        Raises
        ------
        NotFoundError
            If the conversation, ``edit_message_id``, or any attachment is missing/foreign.
        ValidationError
            If ``edit_message_id`` is not a ``user`` message or attachments are ineligible.
        """
        conversation, user_settings, cache_status = await self._load_conversation_and_settings(
            user_id,
            conversation_id,
        )
        user_message, conversation_title, stale_keys = await persist_send_user_turn(
            conversation_repo=self._conversation_repo,
            message_repo=self._message_repo,
            attachment_service=self._attachment_service,
            user_id=user_id,
            conversation=conversation,
            payload=payload,
        )
        return await self._build_prepared_turn(
            user_id=user_id,
            conversation=conversation,
            conversation_title=conversation_title,
            user_settings=user_settings,
            cache_status=cache_status,
            user_message=user_message,
            request_model=payload.model,
            commit_setup=commit_setup,
            stale_storage_keys=stale_keys,
        )

    async def prepare_regenerate_turn(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        payload: RegenerateRequest,
        *,
        commit_setup: bool = False,
    ) -> PreparedChatTurn:
        """Validate regenerate target, truncate suffix, and locate preceding user prompt.

        Raises
        ------
        NotFoundError
            If the conversation or target message does not exist for ``user_id``.
        ValidationError
            If the target is not an ``assistant`` message or has no preceding user turn.
        """
        conversation, user_settings, cache_status = await self._load_conversation_and_settings(
            user_id,
            conversation_id,
        )

        target = await self._message_repo.get_by_id_for_conversation(
            conversation_id,
            message_id,
            user_id=user_id,
        )
        if target is None:
            raise NotFoundError("Message not found")
        if target.role != "assistant":
            raise ValidationError("Only assistant messages can be regenerated")

        preceding_user = await self._message_repo.get_preceding_user_message(
            conversation_id,
            target.sequence,
            user_id=user_id,
        )
        if preceding_user is None:
            raise ValidationError("No preceding user message found")

        stale_keys = await truncate_branch_with_attachments(
            message_repo=self._message_repo,
            attachment_service=self._attachment_service,
            user_id=user_id,
            conversation_id=conversation_id,
            target=target,
            action="Regenerate",
        )
        return await self._build_prepared_turn(
            user_id=user_id,
            conversation=conversation,
            conversation_title=conversation.title,
            user_settings=user_settings,
            cache_status=cache_status,
            user_message=preceding_user,
            request_model=payload.model,
            commit_setup=commit_setup,
            stale_storage_keys=stale_keys,
        )

    async def _persist_assistant_message(
        self,
        user_id: uuid.UUID,
        prepared: PreparedChatTurn,
        accumulator: TurnAccumulator,
        is_stopped: bool,
        started_at: float,
    ) -> tuple[FinalizedAssistantPayload, SSETokenUsage]:
        """Finalize rich blocks, compute telemetry, and persist the assistant message."""
        finalized = finalize_assistant_output(
            accumulator,
            user_prompt=prepared.user_prompt,
            is_stopped=is_stopped,
        )
        usage = compute_token_usage(
            prompt_tokens=accumulator.prompt_tokens,
            eval_tokens=accumulator.eval_tokens,
            started_at=started_at,
            first_chunk_at=accumulator.first_chunk_at,
            finished_at=time.perf_counter(),
            cache_status=prepared.cache_status,
        )
        message = await self._message_repo.create_message(
            prepared.conversation_id,
            role="assistant",
            content=finalized.content,
            thinking=finalized.thinking,
            rich_blocks=finalized.rich_blocks_json,
            is_stopped=is_stopped,
            token_usage=usage.model_dump(),
            user_id=user_id,
            message_id=prepared.assistant_message_id,
        )
        accumulator.assistant_persisted = True
        prepared.persisted_assistant_message = message
        await maybe_commit(self._commit)
        if prepared.stale_storage_keys and self._attachment_service is not None:
            self._attachment_service.delete_storage_files(prepared.stale_storage_keys)
            prepared.stale_storage_keys.clear()
        await self._invalidate_conversation_caches(user_id, prepared.conversation_id)
        logger.info(
            "Persisted assistant message conv_id=%s msg_id=%s model=%s stopped=%s "
            "blocks=%s ttft_ms=%s tok_s=%s cache=%s",
            prepared.conversation_id,
            message.id,
            prepared.model,
            is_stopped,
            len(finalized.all_blocks),
            usage.ttft_ms,
            usage.tokens_per_sec,
            usage.cache_status,
        )
        return finalized, usage

    def _make_persist_callback(
        self,
        user_id: uuid.UUID,
        prepared: PreparedChatTurn,
    ) -> PersistCallback:
        """Build the assistant persistence callback shared by sync and SSE turn loops."""
        async def _persist(
            acc: TurnAccumulator,
            stopped: bool,
            started_at: float,
        ) -> tuple[FinalizedAssistantPayload, SSETokenUsage]:
            return await self._persist_assistant_message(
                user_id,
                prepared,
                acc,
                stopped,
                started_at,
            )

        return _persist

    async def stream_prepared_turn(
        self,
        user_id: uuid.UUID,
        prepared: PreparedChatTurn,
        *,
        is_disconnected: DisconnectCheck | None = None,
    ) -> AsyncIterator[str]:
        """Yield formatted ``event: ...\\ndata: ...\\n\\n`` SSE frames for a prepared turn."""
        async for event_name, payload in generate_turn_events(
            prepared=prepared,
            llm_provider=self._llm_provider,
            app_settings=self._app_settings,
            persist_assistant=self._make_persist_callback(user_id, prepared),
            is_disconnected=is_disconnected,
            raise_on_llm_error=False,
        ):
            yield format_sse_event(event_name, payload)

    async def send_message_stream(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        payload: SendMessageRequest,
        *,
        is_disconnected: DisconnectCheck | None = None,
    ) -> AsyncIterator[str]:
        """Prepare and stream an SSE reply for a new or edited user message."""
        prepared = await self.prepare_send_turn(
            user_id,
            conversation_id,
            payload,
            commit_setup=True,
        )
        async for frame in self.stream_prepared_turn(
            user_id,
            prepared,
            is_disconnected=is_disconnected,
        ):
            yield frame

    async def regenerate_stream(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        payload: RegenerateRequest,
        *,
        is_disconnected: DisconnectCheck | None = None,
    ) -> AsyncIterator[str]:
        """Prepare and stream an SSE reply regenerating a target assistant message."""
        prepared = await self.prepare_regenerate_turn(
            user_id,
            conversation_id,
            message_id,
            payload,
            commit_setup=True,
        )
        async for frame in self.stream_prepared_turn(
            user_id,
            prepared,
            is_disconnected=is_disconnected,
        ):
            yield frame

    async def _run_sync_turn(
        self,
        user_id: uuid.UUID,
        prepared: PreparedChatTurn,
    ) -> ChatTurnResponse:
        """Drain the shared turn generator synchronously and return ``ChatTurnResponse``."""
        async for _event in generate_turn_events(
            prepared=prepared,
            llm_provider=self._llm_provider,
            app_settings=self._app_settings,
            persist_assistant=self._make_persist_callback(user_id, prepared),
            is_disconnected=None,
            raise_on_llm_error=True,
        ):
            pass

        if prepared.persisted_assistant_message is None:  # pragma: no cover - defensive
            raise LLMProviderError("Assistant message was not persisted")

        return ChatTurnResponse(
            conversation_title=prepared.conversation_title,
            user_message=MessageOut.model_validate(prepared.user_message),
            assistant_message=MessageOut.model_validate(prepared.persisted_assistant_message),
        )

    async def send_message(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        payload: SendMessageRequest,
    ) -> ChatTurnResponse:
        """Execute a synchronous chat turn and return user + assistant messages."""
        prepared = await self.prepare_send_turn(
            user_id,
            conversation_id,
            payload,
            commit_setup=False,
        )
        return await self._run_sync_turn(user_id, prepared)

    async def regenerate_message(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        payload: RegenerateRequest,
    ) -> ChatTurnResponse:
        """Execute a synchronous regeneration turn and return user + assistant messages."""
        prepared = await self.prepare_regenerate_turn(
            user_id,
            conversation_id,
            message_id,
            payload,
            commit_setup=False,
        )
        return await self._run_sync_turn(user_id, prepared)
