"""Unit tests for cache-aside and write invalidation across domain services."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.events.cache import (
    CONVERSATIONS_LIST_CACHE_TTL_SECONDS,
    MESSAGES_LIST_CACHE_TTL_SECONDS,
    SETTINGS_CACHE_TTL_SECONDS,
    CacheService,
    conv_messages_cache_key,
    convs_default_cache_key,
)
from app.llm.base import LLMChunk
from app.main import create_app
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import UserSettings
from app.schemas.auth import RegisterRequest
from app.schemas.conversation import ConversationCreate, ConversationUpdate
from app.schemas.message import FeedbackUpdate, RegenerateRequest, SendMessageRequest
from app.schemas.settings import SettingsUpdate
from app.services.auth_service import AuthService
from app.services.chat_stream_service import ChatStreamService
from app.services.conversation_service import ConversationService
from app.services.message_service import MessageService
from app.services.settings_service import SettingsService


class _InMemoryFakeRedis:
    """Minimal async Redis double supporting basic cache-aside operations."""

    def __init__(self) -> None:
        self.store: dict[str, tuple[str, int | None]] = {}

    async def get(self, key: str) -> str | None:
        entry = self.store.get(key)
        return entry[0] if entry is not None else None

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.store[key] = (value, ex)
        return True

    async def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if key in self.store:
                del self.store[key]
                removed += 1
        return removed


class TestServiceCacheIntegrationUnits:
    """Unit tests verifying cache-aside and invalidation hooks on domain services."""

    async def test_settings_service_cache_hit_miss_and_invalidation(self) -> None:
        user_id = uuid.uuid4()
        now = datetime.now(UTC)
        row = UserSettings(
            id=uuid.uuid4(),
            user_id=user_id,
            theme_mode="dark",
            default_model="gemma4:e2b",
            system_prompt=None,
            temperature=0.7,
            stream_responses=True,
            enable_thinking=False,
            updated_at=now,
        )
        repo = AsyncMock()
        repo.get_by_user_id.return_value = row
        repo.upsert_for_user.return_value = row

        cache = CacheService(redis_client=_InMemoryFakeRedis())
        app_settings = Settings(APP_ENV="test")
        service = SettingsService(repo, app_settings, cache_service=cache)

        first, s1 = await service.get_settings_with_status(user_id)
        assert s1 == "miss"
        assert repo.get_by_user_id.await_count == 1

        second, s2 = await service.get_settings_with_status(user_id)
        assert s2 == "hit"
        assert second.theme_mode == first.theme_mode
        assert repo.get_by_user_id.await_count == 1  # DB not hit on cache hit

        await service.update_settings(user_id, SettingsUpdate(theme_mode="light"))
        _third, s3 = await service.get_settings_with_status(user_id)
        assert s3 == "miss"
        assert repo.get_by_user_id.await_count == 2
        assert SETTINGS_CACHE_TTL_SECONDS == 300

    async def test_conversation_service_caches_default_list_only_and_invalidates(self) -> None:
        user_id = uuid.uuid4()
        now = datetime.now(UTC)
        conv = Conversation(
            id=uuid.uuid4(),
            user_id=user_id,
            title="Cached Thread",
            model="gemma4:e2b",
            is_pinned=False,
            created_at=now,
            updated_at=now,
        )
        conv_repo = AsyncMock()
        conv_repo.list_for_user.return_value = ([conv], 1)
        conv_repo.update_for_user.return_value = conv
        conv_repo.delete_for_user.return_value = True
        settings_repo = AsyncMock()

        cache = CacheService(redis_client=_InMemoryFakeRedis())
        service = ConversationService(
            conv_repo,
            settings_repo,
            Settings(APP_ENV="test"),
            cache_service=cache,
        )

        await service.list_conversations(user_id)
        await service.list_conversations(user_id)
        assert conv_repo.list_for_user.await_count == 1

        await service.list_conversations(user_id, q="Cached")
        assert conv_repo.list_for_user.await_count == 2

        await service.update_conversation(
            user_id,
            conv.id,
            ConversationUpdate(title="Renamed"),
        )
        await service.list_conversations(user_id)
        assert conv_repo.list_for_user.await_count == 3

        await cache.set_json(
            conv_messages_cache_key(user_id, conv.id),
            {"items": [], "total": 0, "limit": 100, "offset": 0},
            MESSAGES_LIST_CACHE_TTL_SECONDS,
        )
        await service.delete_conversation(user_id, conv.id)
        assert await cache.get_json(convs_default_cache_key(user_id)) is None
        assert await cache.get_json(conv_messages_cache_key(user_id, conv.id)) is None
        assert CONVERSATIONS_LIST_CACHE_TTL_SECONDS == 120

    async def test_message_service_verifies_ownership_before_cache_read(self) -> None:
        owner_id = uuid.uuid4()
        attacker_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        now = datetime.now(UTC)
        conv = Conversation(
            id=conv_id,
            user_id=owner_id,
            title="Secret",
            model="gemma4:e2b",
            is_pinned=False,
            created_at=now,
            updated_at=now,
        )
        msg = Message(
            id=uuid.uuid4(),
            conversation_id=conv_id,
            sequence=1,
            role="user",
            content="Secret msg",
            is_stopped=False,
            created_at=now,
        )
        msg_repo = AsyncMock()
        msg_repo.list_visible_messages.return_value = ([msg], 1)
        msg_repo.update_feedback.return_value = msg

        conv_repo = AsyncMock()
        conv_repo.get_by_id_for_user.side_effect = (
            lambda cid, uid: conv if (cid == conv_id and uid == owner_id) else None
        )

        cache = CacheService(redis_client=_InMemoryFakeRedis())
        await cache.set_json(
            conv_messages_cache_key(attacker_id, conv_id),
            {"items": [], "total": 999, "limit": 100, "offset": 0},
            120,
        )

        service = MessageService(msg_repo, conv_repo, cache_service=cache)
        page1 = await service.list_messages(owner_id, conv_id)
        page2 = await service.list_messages(owner_id, conv_id)
        assert page1.total == 1
        assert page2.total == 1
        assert msg_repo.list_visible_messages.await_count == 1

        with pytest.raises(NotFoundError):
            await service.list_messages(attacker_id, conv_id)

        await service.update_feedback(owner_id, conv_id, msg.id, FeedbackUpdate(feedback="up"))
        assert await cache.get_json(conv_messages_cache_key(owner_id, conv_id)) is None

    async def test_chat_stream_service_uses_settings_cache_and_invalidates_lists(self) -> None:
        user_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        now = datetime.now(UTC)
        conv = Conversation(
            id=conv_id,
            user_id=user_id,
            title="Cached Chat",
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
            system_prompt=None,
            temperature=0.7,
            stream_responses=True,
            enable_thinking=False,
            updated_at=now,
        )
        stored: list[Message] = []

        async def _create_msg(cid: uuid.UUID, **kwargs: Any) -> Message:
            m = Message(
                id=kwargs.get("message_id") or uuid.uuid4(),
                conversation_id=cid,
                sequence=len(stored) + 1,
                role=kwargs["role"],
                content=kwargs["content"],
                thinking=kwargs.get("thinking"),
                rich_blocks=kwargs.get("rich_blocks"),
                is_stopped=kwargs.get("is_stopped", False),
                token_usage=kwargs.get("token_usage"),
                created_at=now,
            )
            stored.append(m)
            return m

        conv_repo = AsyncMock()
        conv_repo.get_by_id_for_user.return_value = conv
        msg_repo = AsyncMock()
        msg_repo.create_message.side_effect = _create_msg
        msg_repo.list_recent_visible_messages.side_effect = lambda *a, **k: list(stored)
        msg_repo.get_by_id_for_conversation.side_effect = lambda cid, mid, **k: next(
            (m for m in stored if m.id == mid),
            None,
        )
        msg_repo.get_preceding_user_message.side_effect = lambda cid, seq, **k: stored[0]
        msg_repo.truncate_from_sequence = AsyncMock()

        settings_repo = AsyncMock()
        settings_repo.get_by_user_id.return_value = user_settings

        class _SimpleProvider:
            async def stream_chat(self, **_kwargs: Any) -> AsyncIterator[LLMChunk]:
                yield LLMChunk(kind="token", delta="Reply")
                yield LLMChunk(kind="done", prompt_tokens=5, eval_tokens=3)

        cache = CacheService(redis_client=_InMemoryFakeRedis())
        await cache.set_json(convs_default_cache_key(user_id), {"stale": True}, 120)
        await cache.set_json(conv_messages_cache_key(user_id, conv_id), {"stale": True}, 120)

        chat_svc = ChatStreamService(
            conversation_repo=conv_repo,
            message_repo=msg_repo,
            settings_repo=settings_repo,
            llm_provider=_SimpleProvider(),  # type: ignore[arg-type]
            app_settings=Settings(APP_ENV="test"),
            commit=AsyncMock(),
            cache_service=cache,
        )

        r1 = await chat_svc.send_message(user_id, conv_id, SendMessageRequest(content="Hi"))
        assert r1.assistant_message.token_usage is not None
        assert r1.assistant_message.token_usage["cache_status"] == "miss"
        assert await cache.get_json(convs_default_cache_key(user_id)) is None
        assert await cache.get_json(conv_messages_cache_key(user_id, conv_id)) is None

        await cache.set_json(conv_messages_cache_key(user_id, conv_id), {"stale": True}, 120)
        r2 = await chat_svc.regenerate_message(
            user_id,
            conv_id,
            r1.assistant_message.id,
            RegenerateRequest(),
        )
        assert r2.assistant_message.token_usage is not None
        assert r2.assistant_message.token_usage["cache_status"] == "hit"
        assert await cache.get_json(conv_messages_cache_key(user_id, conv_id)) is None

    async def test_app_lifespan_initializes_and_closes_cache_service(self) -> None:
        test_app = create_app(Settings(APP_ENV="test"))
        async with test_app.router.lifespan_context(test_app):
            assert isinstance(test_app.state.cache_service, CacheService)

    async def test_write_services_commit_before_cache_invalidation_and_return(self) -> None:
        """All write services must commit DB transactions before Redis invalidation/population."""
        user_id = uuid.uuid4()
        conv_id = uuid.uuid4()
        msg_id = uuid.uuid4()
        now = datetime.now(UTC)
        app_settings = Settings(APP_ENV="test")
        events: list[str] = []

        class _TrackingCache(CacheService):
            async def delete(self, key: str) -> None:
                events.append(f"cache_del:{key.split(':')[1]}")
                await super().delete(key)

            async def set_json(self, key: str, value: Any, ttl_seconds: int) -> None:
                events.append(f"cache_set:{key.split(':')[1]}")
                await super().set_json(key, value, ttl_seconds)

        async def commit_hook() -> None:
            events.append("commit")

        cache = _TrackingCache(redis_client=_InMemoryFakeRedis())

        # 1. AuthService.register commits User + UserSettings before returning token
        from app.models.user import User

        user_repo = AsyncMock()
        user_repo.get_by_email.return_value = None
        user_repo.create_user_with_default_settings.return_value = User(
            id=user_id,
            email="commit@example.com",
            username="CommitTester",
            hashed_password="hash",
            is_active=True,
            created_at=now,
        )
        auth_svc = AuthService(user_repo, app_settings, cache_service=cache, commit=commit_hook)
        await auth_svc.register(
            RegisterRequest(
                email="commit@example.com",
                username="CommitTester",
                password="Password123!",
            )
        )
        assert events == ["commit"]
        events.clear()

        # 2. SettingsService commits auto-create before set_json, and update before delete
        default_settings = UserSettings(
            id=uuid.uuid4(),
            user_id=user_id,
            theme_mode="light",
            default_model="gemma4:e2b",
            system_prompt=None,
            temperature=0.3,
            stream_responses=True,
            enable_thinking=False,
            updated_at=now,
        )
        settings_repo = AsyncMock()
        settings_repo.get_by_user_id.return_value = None
        settings_repo.create_default_for_user.return_value = default_settings
        settings_repo.upsert_for_user.return_value = default_settings
        settings_svc = SettingsService(
            settings_repo, app_settings, cache_service=cache, commit=commit_hook
        )
        await settings_svc.get_settings_with_status(user_id)
        await settings_svc.update_settings(user_id, SettingsUpdate(theme_mode="dark"))
        assert events == ["commit", "cache_set:settings", "commit", "cache_del:settings"]
        events.clear()

        # 3. ConversationService commits create/update/delete before cache invalidation
        conv = Conversation(
            id=conv_id,
            user_id=user_id,
            title="New Chat",
            model="gemma4:e2b",
            is_pinned=False,
            created_at=now,
            updated_at=now,
        )
        conv_repo = AsyncMock()
        conv_repo.create_for_user.return_value = conv
        conv_repo.update_for_user.return_value = conv
        conv_repo.delete_for_user.return_value = True
        conv_repo.get_by_id_for_user.return_value = conv
        settings_repo.get_by_user_id.return_value = default_settings
        conv_svc = ConversationService(
            conv_repo, settings_repo, app_settings, cache_service=cache, commit=commit_hook
        )
        await conv_svc.create_conversation(user_id, ConversationCreate())
        await conv_svc.update_conversation(user_id, conv_id, ConversationUpdate(title="Renamed"))
        await conv_svc.delete_conversation(user_id, conv_id)
        assert events == [
            "commit",
            "cache_del:convs",
            "commit",
            "cache_del:convs",
            "commit",
            "cache_del:convs",
            "cache_del:conv",
        ]
        events.clear()

        # 4. MessageService.update_feedback commits before invalidating messages cache
        msg_repo = AsyncMock()
        msg_repo.update_feedback.return_value = Message(
            id=msg_id,
            conversation_id=conv_id,
            sequence=1,
            role="assistant",
            content="Hi",
            is_stopped=False,
            created_at=now,
        )
        msg_svc = MessageService(
            msg_repo, conv_repo, cache_service=cache, commit=commit_hook
        )
        await msg_svc.update_feedback(user_id, conv_id, msg_id, FeedbackUpdate(feedback="up"))
        assert events == ["commit", "cache_del:conv"]
