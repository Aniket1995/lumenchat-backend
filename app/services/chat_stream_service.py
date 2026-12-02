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
from app.services.chat_helpers import (
    DEFAULT_CONVERSATION_TITLE,
    FinalizedAssistantPayload,
    PreparedChatTurn,
    TurnAccumulator,
    build_llm_history,
    compute_token_usage,
    derive_conversation_title,
    finalize_assistant_output,
    resolve_effective_model,
)
from app.services.chat_turn_runner import DisconnectCheck, generate_turn_events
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
    ) -> None:
        """Bind repositories, LLM provider, runtime config, and optional hooks."""
        self._conversation_repo = conversation_repo
        self._message_repo = message_repo
        self._settings_repo = settings_repo
        self._llm_provider = llm_provider
        self._app_settings = app_settings
        self._commit = commit
        self._cache = cache_service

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
    ) -> PreparedChatTurn:
        """Assemble bounded LLM history, resolve model precedence, and commit setup."""
        history = await self._message_repo.list_recent_visible_messages(
            conversation.id,
            user_id=user_id,
            limit=max(1, self._app_settings.MAX_HISTORY_MESSAGES),
        )
        llm_messages = build_llm_history(
            history,
            system_prompt=user_settings.system_prompt,
        )
        effective_model = resolve_effective_model(
            request_model=request_model,
            conversation_model=conversation.model,
            settings_default_model=user_settings.default_model,
            app_default_model=self._app_settings.OLLAMA_DEFAULT_MODEL,
        )
        if commit_setup:
            # WHY: Commit user message, truncation, and auto-title before opening
            # an SSE response so an immediate client disconnect never drops them.
            await maybe_commit(self._commit)
        await self._invalidate_conversation_caches(user_id, conversation.id)

        return PreparedChatTurn(
            conversation_id=conversation.id,
            conversation_title=conversation_title,
            user_message=user_message,
            assistant_message_id=uuid.uuid4(),
            model=effective_model,
            temperature=user_settings.temperature,
            enable_thinking=user_settings.enable_thinking,
            llm_messages=llm_messages,
            user_prompt=user_message.content,
            cache_status=cache_status,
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
            If the conversation or ``edit_message_id`` is missing or foreign.
        ValidationError
            If ``edit_message_id`` does not reference a ``user`` message.
        """
        conversation, user_settings, cache_status = await self._load_conversation_and_settings(
            user_id,
            conversation_id,
        )

        if payload.edit_message_id is not None:
            target = await self._message_repo.get_by_id_for_conversation(
                conversation_id,
                payload.edit_message_id,
                user_id=user_id,
            )
            if target is None:
                raise NotFoundError("Message not found")
            if target.role != "user":
                raise ValidationError("Only user messages can be edited")
            truncated = await self._message_repo.truncate_from_sequence(
                conversation_id,
                target.sequence,
                user_id=user_id,
            )
            logger.info(
                "Edit-and-resend truncated suffix conv_id=%s target_msg_id=%s deleted=%s",
                conversation_id,
                target.id,
                truncated,
            )

        conversation_title = conversation.title
        if conversation.title == DEFAULT_CONVERSATION_TITLE:
            conversation_title = derive_conversation_title(payload.content)
            await self._conversation_repo.update_for_user(
                conversation_id,
                user_id,
                {"title": conversation_title},
            )
            logger.info(
                "Auto-titled conversation conv_id=%s title=%r",
                conversation_id,
                conversation_title,
            )

        user_message = await self._message_repo.create_message(
            conversation_id,
            role="user",
            content=payload.content,
            user_id=user_id,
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

        truncated = await self._message_repo.truncate_from_sequence(
            conversation_id,
            target.sequence,
            user_id=user_id,
        )
        logger.info(
            "Regenerate truncated suffix conv_id=%s target_msg_id=%s deleted=%s",
            conversation_id,
            target.id,
            truncated,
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

    async def stream_prepared_turn(
        self,
        user_id: uuid.UUID,
        prepared: PreparedChatTurn,
        *,
        is_disconnected: DisconnectCheck | None = None,
    ) -> AsyncIterator[str]:
        """Yield formatted ``event: ...\\ndata: ...\\n\\n`` SSE frames for a prepared turn."""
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

        async for event_name, payload in generate_turn_events(
            prepared=prepared,
            llm_provider=self._llm_provider,
            app_settings=self._app_settings,
            persist_assistant=_persist,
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

        async for _event in generate_turn_events(
            prepared=prepared,
            llm_provider=self._llm_provider,
            app_settings=self._app_settings,
            persist_assistant=_persist,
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
