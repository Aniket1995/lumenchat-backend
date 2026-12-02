"""Business logic for user-scoped message history retrieval, caching, and feedback."""

from __future__ import annotations

import logging
import uuid

from pydantic import ValidationError as PydanticValidationError

from app.core.exceptions import NotFoundError
from app.events.cache import (
    MESSAGES_LIST_CACHE_TTL_SECONDS,
    CacheService,
    conv_messages_cache_key,
)
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.message_repository import MessageRepository
from app.schemas.message import FeedbackUpdate, MessageOut, PaginatedMessages
from app.services.transaction import CommitCallback, maybe_commit

logger = logging.getLogger(__name__)
DEFAULT_MESSAGES_LIMIT = 100


class MessageService:
    """Service orchestrating chronological message reads, caching, and feedback updates."""

    def __init__(
        self,
        message_repo: MessageRepository,
        conversation_repo: ConversationRepository,
        cache_service: CacheService | None = None,
        *,
        commit: CommitCallback | None = None,
    ) -> None:
        """Initialize ``MessageService`` with repositories and optional ``CacheService``."""
        self._message_repo = message_repo
        self._conversation_repo = conversation_repo
        self._cache = cache_service
        self._commit = commit

    async def list_messages(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        *,
        limit: int = DEFAULT_MESSAGES_LIMIT,
        offset: int = 0,
    ) -> PaginatedMessages:
        """Return paginated visible messages for a user-owned conversation.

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
            # WHY: Ownership MUST be verified against PostgreSQL BEFORE any cache
            # lookup so a foreign user can never hit or enumerate cached messages
            # and always receives 404.
            logger.warning(
                "List messages denied/not found conv_id=%s user_id=%s",
                conversation_id,
                user_id,
            )
            raise NotFoundError("Conversation not found")

        is_default_page = limit == DEFAULT_MESSAGES_LIMIT and offset == 0
        cache_key = conv_messages_cache_key(user_id, conversation_id)
        if is_default_page and self._cache is not None:
            cached = await self._cache.get_json(cache_key)
            if cached is not None:
                try:
                    return PaginatedMessages.model_validate(cached)
                except PydanticValidationError:
                    logger.warning("Messages cache payload invalid key=%s", cache_key)

        items, total = await self._message_repo.list_visible_messages(
            conversation_id,
            user_id=user_id,
            limit=limit,
            offset=offset,
        )
        result = PaginatedMessages(
            items=[MessageOut.model_validate(msg) for msg in items],
            total=total,
            limit=limit,
            offset=offset,
        )
        if is_default_page and self._cache is not None:
            await self._cache.set_json(
                cache_key,
                result.model_dump(mode="json"),
                MESSAGES_LIST_CACHE_TTL_SECONDS,
            )
        return result

    async def update_feedback(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        payload: FeedbackUpdate,
    ) -> MessageOut:
        """Set or clear feedback on a visible message in a user-owned conversation.

        Raises
        ------
        NotFoundError
            If the conversation or visible message does not exist for ``user_id``.
        """
        conversation = await self._conversation_repo.get_by_id_for_user(
            conversation_id,
            user_id,
        )
        if conversation is None:
            logger.warning(
                "Feedback denied/not found conv_id=%s user_id=%s",
                conversation_id,
                user_id,
            )
            raise NotFoundError("Conversation not found")

        updated = await self._message_repo.update_feedback(
            conversation_id,
            message_id,
            payload.feedback,
            user_id=user_id,
        )
        if updated is None:
            logger.warning(
                "Feedback target message not found conv_id=%s msg_id=%s user_id=%s",
                conversation_id,
                message_id,
                user_id,
            )
            raise NotFoundError("Message not found")

        await maybe_commit(self._commit)
        if self._cache is not None:
            await self._cache.delete(conv_messages_cache_key(user_id, conversation_id))
        logger.info(
            "Updated message feedback conv_id=%s msg_id=%s feedback=%s",
            conversation_id,
            message_id,
            payload.feedback,
        )
        return MessageOut.model_validate(updated)
