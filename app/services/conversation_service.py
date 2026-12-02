"""Business logic for user-owned conversation CRUD, search, caching, and pagination."""

from __future__ import annotations

import logging
import uuid
from datetime import date

from pydantic import ValidationError as PydanticValidationError

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.events.cache import (
    CONVERSATIONS_LIST_CACHE_TTL_SECONDS,
    CacheService,
    conv_messages_cache_key,
    convs_default_cache_key,
)
from app.repositories.attachment_repository import AttachmentRepository
from app.repositories.conversation_repository import ConversationRepository
from app.repositories.settings_repository import SettingsRepository
from app.schemas.conversation import (
    ConversationCreate,
    ConversationOut,
    ConversationUpdate,
    PaginatedConversations,
)
from app.services.attachment_service import AttachmentService
from app.services.transaction import CommitCallback, maybe_commit

logger = logging.getLogger(__name__)
DEFAULT_CONVERSATION_TITLE = "New Chat"
DEFAULT_CONVERSATIONS_LIMIT = 20


def _is_default_list_query(
    *,
    q: str | None,
    date_from: date | None,
    date_to: date | None,
    limit: int,
    offset: int,
) -> bool:
    """Return ``True`` when query params match the default unfiltered first page."""
    has_q = bool(q and q.strip())
    return (
        not has_q
        and date_from is None
        and date_to is None
        and offset == 0
        and limit == DEFAULT_CONVERSATIONS_LIMIT
    )


class ConversationService:
    """Service orchestrating user-scoped conversation CRUD, filtering, and caching."""

    def __init__(
        self,
        conversation_repo: ConversationRepository,
        settings_repo: SettingsRepository,
        app_settings: Settings,
        cache_service: CacheService | None = None,
        *,
        commit: CommitCallback | None = None,
        attachment_repo: AttachmentRepository | None = None,
        attachment_service: AttachmentService | None = None,
    ) -> None:
        """Initialize ``ConversationService`` with repositories, config, and optional cache."""
        self._conversation_repo = conversation_repo
        self._settings_repo = settings_repo
        self._app_settings = app_settings
        self._cache = cache_service
        self._commit = commit
        self._attachment_repo = attachment_repo
        self._attachment_service = attachment_service

    async def _invalidate_default_list(self, user_id: uuid.UUID) -> None:
        """Invalidate the cached default conversation list for ``user_id``."""
        if self._cache is not None:
            await self._cache.delete(convs_default_cache_key(user_id))

    async def list_conversations(
        self,
        user_id: uuid.UUID,
        *,
        q: str | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
        limit: int = DEFAULT_CONVERSATIONS_LIMIT,
        offset: int = 0,
    ) -> PaginatedConversations:
        """Return paginated conversations for ``user_id`` matching optional filters."""
        use_cache = self._cache is not None and _is_default_list_query(
            q=q,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            offset=offset,
        )
        cache_key = convs_default_cache_key(user_id)
        if use_cache and self._cache is not None:
            cached = await self._cache.get_json(cache_key)
            if cached is not None:
                try:
                    return PaginatedConversations.model_validate(cached)
                except PydanticValidationError:
                    pass

        items, total = await self._conversation_repo.list_for_user(
            user_id,
            q=q,
            date_from=date_from,
            date_to=date_to,
            limit=limit,
            offset=offset,
        )
        result = PaginatedConversations(
            items=[ConversationOut.model_validate(conv) for conv in items],
            total=total,
            limit=limit,
            offset=offset,
        )
        if use_cache and self._cache is not None:
            await self._cache.set_json(
                cache_key,
                result.model_dump(mode="json"),
                CONVERSATIONS_LIST_CACHE_TTL_SECONDS,
            )
        return result

    async def create_conversation(
        self,
        user_id: uuid.UUID,
        payload: ConversationCreate,
    ) -> ConversationOut:
        """Create a new conversation with title and user-settings model defaults."""
        title = payload.title or DEFAULT_CONVERSATION_TITLE

        model = payload.model
        if model is None:
            user_settings = await self._settings_repo.get_by_user_id(user_id)
            if user_settings is None:
                # WHY: Auto-create missing UserSettings so users seeded or migrated
                # without a settings row still inherit the configured default model.
                user_settings = await self._settings_repo.create_default_for_user(
                    user_id,
                    default_model=self._app_settings.OLLAMA_DEFAULT_MODEL,
                )
            model = user_settings.default_model

        created = await self._conversation_repo.create_for_user(
            user_id,
            title=title,
            model=model,
        )
        await maybe_commit(self._commit)
        await self._invalidate_default_list(user_id)
        logger.info(
            "Created conversation conv_id=%s user_id=%s model=%s",
            created.id,
            user_id,
            model,
        )
        return ConversationOut.model_validate(created)

    async def get_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> ConversationOut:
        """Return a single user-owned conversation.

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
            # WHY: Return 404 for both missing and foreign conversations to prevent
            # cross-user resource ID enumeration.
            logger.warning(
                "Conversation not found or foreign conv_id=%s user_id=%s",
                conversation_id,
                user_id,
            )
            raise NotFoundError("Conversation not found")
        return ConversationOut.model_validate(conversation)

    async def update_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        payload: ConversationUpdate,
    ) -> ConversationOut:
        """Partially update a user-owned conversation (title, pin state, or model).

        Raises
        ------
        NotFoundError
            If the conversation does not exist or belongs to another user.
        """
        updates = payload.model_dump(exclude_unset=True)
        updated = await self._conversation_repo.update_for_user(
            conversation_id,
            user_id,
            updates,
        )
        if updated is None:
            logger.warning(
                "Update conversation failed (not found) conv_id=%s user_id=%s",
                conversation_id,
                user_id,
            )
            raise NotFoundError("Conversation not found")
        await maybe_commit(self._commit)
        await self._invalidate_default_list(user_id)
        logger.info(
            "Updated conversation conv_id=%s user_id=%s fields=%s",
            conversation_id,
            user_id,
            sorted(updates.keys()),
        )
        return ConversationOut.model_validate(updated)

    async def delete_conversation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
    ) -> None:
        """Delete a user-owned conversation and cascade-remove its messages and attachments.

        Raises
        ------
        NotFoundError
            If the conversation does not exist or belongs to another user.
        """
        storage_keys: list[str] = []
        if self._attachment_repo is not None:
            storage_keys = await self._attachment_repo.list_storage_keys_for_conversation(
                conversation_id,
                user_id,
            )

        deleted = await self._conversation_repo.delete_for_user(conversation_id, user_id)
        if not deleted:
            logger.warning(
                "Delete conversation failed (not found) conv_id=%s user_id=%s",
                conversation_id,
                user_id,
            )
            raise NotFoundError("Conversation not found")
        await maybe_commit(self._commit)
        # WHY: Delete disk binaries only after DB commit so failed commits do not lose files.
        if storage_keys and self._attachment_service is not None:
            self._attachment_service.delete_storage_files(storage_keys)
        await self._invalidate_default_list(user_id)
        if self._cache is not None:
            await self._cache.delete(conv_messages_cache_key(user_id, conversation_id))
        logger.info("Deleted conversation conv_id=%s user_id=%s", conversation_id, user_id)
