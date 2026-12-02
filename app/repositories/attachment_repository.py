"""User-scoped attachment persistence, linking, and cleanup repository."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.attachment import Attachment
from app.models.message import Message


class AttachmentRepository:
    """Async SQLAlchemy repository for ``Attachment`` rows scoped by ``user_id``."""

    def __init__(self, session: AsyncSession) -> None:
        """Bind the repository to a request-scoped ``AsyncSession``."""
        self._session = session

    async def create(
        self,
        *,
        user_id: uuid.UUID,
        kind: str,
        filename: str,
        mime_type: str,
        size_bytes: int,
        storage_key: str,
        attachment_id: uuid.UUID | None = None,
        conversation_id: uuid.UUID | None = None,
        message_id: uuid.UUID | None = None,
        width: int | None = None,
        height: int | None = None,
        page_count: int | None = None,
        extracted_text: str | None = None,
    ) -> Attachment:
        """Persist a new ``Attachment`` record owned by ``user_id`` and refresh defaults."""
        kwargs: dict[str, Any] = {
            "user_id": user_id,
            "conversation_id": conversation_id,
            "message_id": message_id,
            "kind": kind,
            "filename": filename,
            "mime_type": mime_type,
            "size_bytes": size_bytes,
            "storage_key": storage_key,
            "width": width,
            "height": height,
            "page_count": page_count,
            "extracted_text": extracted_text,
        }
        if attachment_id is not None:
            kwargs["id"] = attachment_id

        attachment = Attachment(**kwargs)
        self._session.add(attachment)
        await self._session.flush()
        await self._session.refresh(attachment)
        return attachment

    async def get_by_id_for_user(
        self,
        attachment_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Attachment | None:
        """Return an attachment if owned by ``user_id``, otherwise ``None``."""
        stmt = select(Attachment).where(
            Attachment.id == attachment_id,
            Attachment.user_id == user_id,
        )
        return await self._session.scalar(stmt)

    async def get_many_for_user(
        self,
        attachment_ids: Sequence[uuid.UUID],
        user_id: uuid.UUID,
    ) -> list[Attachment]:
        """Return all attachments matching ``attachment_ids`` that belong to ``user_id``."""
        if not attachment_ids:
            return []
        stmt = (
            select(Attachment)
            .where(
                Attachment.id.in_(list(attachment_ids)),
                Attachment.user_id == user_id,
            )
            .order_by(Attachment.created_at.asc())
        )
        return list((await self._session.scalars(stmt)).all())

    async def link_to_message(
        self,
        attachment_ids: Sequence[uuid.UUID],
        *,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
    ) -> None:
        """Bind user-owned draft attachments to ``conversation_id`` and ``message_id``.

        WHY: Filtering by ``Attachment.user_id == user_id`` prevents cross-user
        attachment hijacking even if a caller guesses another user's UUID.
        """
        if not attachment_ids:
            return
        stmt = (
            update(Attachment)
            .where(
                Attachment.id.in_(list(attachment_ids)),
                Attachment.user_id == user_id,
            )
            .values(
                conversation_id=conversation_id,
                message_id=message_id,
            )
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def unlink_from_message(
        self,
        attachment_ids: Sequence[uuid.UUID],
        *,
        user_id: uuid.UUID,
    ) -> None:
        """Detach ``attachment_ids`` from their message prior to sequence truncation.

        WHY: Preserves retained attachments across Edit & Resend so PostgreSQL
        ``ON DELETE CASCADE`` on ``messages.id`` does not destroy them.
        """
        if not attachment_ids:
            return
        stmt = (
            update(Attachment)
            .where(
                Attachment.id.in_(list(attachment_ids)),
                Attachment.user_id == user_id,
            )
            .values(message_id=None)
        )
        await self._session.execute(stmt)
        await self._session.flush()

    async def list_storage_keys_for_conversation(
        self,
        conversation_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> list[str]:
        """Return all disk ``storage_key`` values linked to ``conversation_id`` for ``user_id``."""
        stmt = select(Attachment.storage_key).where(
            Attachment.conversation_id == conversation_id,
            Attachment.user_id == user_id,
        )
        return list((await self._session.scalars(stmt)).all())

    async def list_storage_keys_for_conversation_from_sequence(
        self,
        conversation_id: uuid.UUID,
        min_sequence: int,
        *,
        user_id: uuid.UUID,
        exclude_attachment_ids: Sequence[uuid.UUID] = (),
    ) -> list[str]:
        """Return storage keys of attachments on messages with ``sequence >= min_sequence``."""
        stmt = (
            select(Attachment.storage_key)
            .join(Message, Attachment.message_id == Message.id)
            .where(
                Message.conversation_id == conversation_id,
                Message.sequence >= min_sequence,
                Attachment.user_id == user_id,
            )
        )
        if exclude_attachment_ids:
            stmt = stmt.where(Attachment.id.notin_(list(exclude_attachment_ids)))
        return list((await self._session.scalars(stmt)).all())

    async def delete_for_user(
        self,
        attachment_id: uuid.UUID,
        user_id: uuid.UUID,
    ) -> Attachment | None:
        """Delete a user-owned attachment row and return it so disk cleanup can proceed."""
        attachment = await self.get_by_id_for_user(attachment_id, user_id)
        if attachment is None:
            return None
        await self._session.delete(attachment)
        await self._session.flush()
        return attachment
