"""Turn setup helpers for attachment validation, branch truncation, and history assembly.

Keeps ``chat_stream_service.py`` concise and strictly below 500 LOC while isolating
multimodal attachment linking and edit/regenerate branch-truncation mechanics.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal

from app.core.config import Settings
from app.core.exceptions import NotFoundError, ValidationError
from app.models.attachment import Attachment
from app.models.conversation import Conversation
from app.models.message import Message
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.message_repository import MessageRepository
from app.schemas.message import SendMessageRequest
from app.schemas.settings import SettingsOut
from app.services.attachment_service import AttachmentService
from app.services.chat_helpers import (
    ATTACHMENT_FALLBACK_PROMPT,
    DEFAULT_CONVERSATION_TITLE,
    PreparedChatTurn,
    build_llm_history,
    derive_conversation_title,
    resolve_effective_model,
    safe_message_attachments,
)
from app.services.transaction import CommitCallback, maybe_commit

logger = logging.getLogger(__name__)
CacheInvalidator = Callable[[uuid.UUID, uuid.UUID], Awaitable[None]]


async def validate_send_attachments(
    attachment_service: AttachmentService | None,
    *,
    user_id: uuid.UUID,
    attachment_ids: Sequence[uuid.UUID],
    conversation_id: uuid.UUID,
    edit_message_id: uuid.UUID | None,
) -> list[Attachment]:
    """Validate attachment IDs before mutating messages or truncating history."""
    if not attachment_ids:
        return []
    if attachment_service is None:
        raise ValidationError("Attachments are not configured")
    return await attachment_service.validate_and_prepare_for_send(
        user_id,
        attachment_ids,
        conversation_id=conversation_id,
        edit_message_id=edit_message_id,
    )


async def truncate_branch_with_attachments(
    *,
    message_repo: MessageRepository,
    attachment_service: AttachmentService | None,
    user_id: uuid.UUID,
    conversation_id: uuid.UUID,
    target: Message,
    action: str,
    retain_attachment_ids: Sequence[uuid.UUID] = (),
) -> list[str]:
    """Detach retained attachments, collect stale keys, and truncate ``>= target.sequence``."""
    stale_keys: list[str] = []
    if attachment_service is not None:
        stale_keys = await attachment_service.prepare_for_truncation(
            user_id,
            conversation_id,
            target.sequence,
            retain_attachment_ids=retain_attachment_ids,
        )
    truncated = await message_repo.truncate_from_sequence(
        conversation_id,
        target.sequence,
        user_id=user_id,
    )
    logger.info(
        "%s truncated suffix conv_id=%s target_msg_id=%s deleted=%s",
        action,
        conversation_id,
        target.id,
        truncated,
    )
    return stale_keys


async def persist_send_user_turn(
    *,
    conversation_repo: ConversationRepository,
    message_repo: MessageRepository,
    attachment_service: AttachmentService | None,
    user_id: uuid.UUID,
    conversation: Conversation,
    payload: SendMessageRequest,
) -> tuple[Message, str, list[str]]:
    """Validate attachments, apply optional edit truncation, auto-title, and create user msg."""
    validated_attachments = await validate_send_attachments(
        attachment_service,
        user_id=user_id,
        attachment_ids=payload.attachment_ids,
        conversation_id=conversation.id,
        edit_message_id=payload.edit_message_id,
    )
    validated_ids = [att.id for att in validated_attachments]

    stale_keys: list[str] = []
    if payload.edit_message_id is not None:
        target = await message_repo.get_by_id_for_conversation(
            conversation.id,
            payload.edit_message_id,
            user_id=user_id,
        )
        if target is None:
            raise NotFoundError("Message not found")
        if target.role != "user":
            raise ValidationError("Only user messages can be edited")
        stale_keys = await truncate_branch_with_attachments(
            message_repo=message_repo,
            attachment_service=attachment_service,
            user_id=user_id,
            conversation_id=conversation.id,
            target=target,
            action="Edit-and-resend",
            retain_attachment_ids=validated_ids,
        )

    conversation_title = conversation.title
    if conversation.title == DEFAULT_CONVERSATION_TITLE:
        conversation_title = derive_conversation_title(
            payload.content,
            attachments=validated_attachments,
        )
        await conversation_repo.update_for_user(
            conversation.id,
            user_id,
            {"title": conversation_title},
        )
        logger.info("Auto-titled conv_id=%s title=%r", conversation.id, conversation_title)

    user_message = await message_repo.create_message(
        conversation.id,
        role="user",
        content=payload.content,
        user_id=user_id,
    )
    if validated_ids and attachment_service is not None:
        await attachment_service.link_to_message(
            user_id,
            conversation.id,
            user_message.id,
            validated_ids,
        )
    return user_message, conversation_title, stale_keys


async def assemble_prepared_turn(
    *,
    message_repo: MessageRepository,
    attachment_service: AttachmentService | None,
    app_settings: Settings,
    commit: CommitCallback | None,
    invalidate_caches: CacheInvalidator,
    user_id: uuid.UUID,
    conversation: Conversation,
    conversation_title: str,
    user_settings: SettingsOut,
    cache_status: Literal["hit", "miss"],
    user_message: Message,
    request_model: str | None,
    commit_setup: bool,
    stale_storage_keys: Sequence[str] = (),
) -> PreparedChatTurn:
    """Hydrate multimodal LLM history, resolve model precedence, and commit SSE setup."""
    history = await message_repo.list_recent_visible_messages(
        conversation.id,
        user_id=user_id,
        limit=max(1, app_settings.MAX_HISTORY_MESSAGES),
    )
    synced_user_msg = next(
        (m for m in reversed(history) if m.id == user_message.id),
        user_message,
    )
    encode_image = (
        attachment_service.encode_image_for_vision
        if attachment_service is not None
        else None
    )
    llm_messages = build_llm_history(
        history,
        system_prompt=user_settings.system_prompt,
        encode_image=encode_image,
        max_pdf_context_chars=app_settings.MAX_PDF_CONTEXT_CHARS,
        max_vision_turns=app_settings.MAX_VISION_HISTORY_TURNS,
    )
    effective_model = resolve_effective_model(
        request_model=request_model,
        conversation_model=conversation.model,
        settings_default_model=user_settings.default_model,
        app_default_model=app_settings.OLLAMA_DEFAULT_MODEL,
    )
    remaining_stale = list(stale_storage_keys)
    if commit_setup:
        # WHY: Commit user message, truncation, and auto-title before opening
        # an SSE response so an immediate client disconnect never drops them.
        await maybe_commit(commit)
        if remaining_stale and attachment_service is not None:
            attachment_service.delete_storage_files(remaining_stale)
            remaining_stale.clear()
    await invalidate_caches(user_id, conversation.id)

    user_prompt = synced_user_msg.content or (
        ATTACHMENT_FALLBACK_PROMPT if safe_message_attachments(synced_user_msg) else ""
    )
    return PreparedChatTurn(
        conversation_id=conversation.id,
        conversation_title=conversation_title,
        user_message=synced_user_msg,
        assistant_message_id=uuid.uuid4(),
        model=effective_model,
        temperature=user_settings.temperature,
        enable_thinking=user_settings.enable_thinking,
        llm_messages=llm_messages,
        user_prompt=user_prompt,
        cache_status=cache_status,
        stale_storage_keys=remaining_stale,
    )
