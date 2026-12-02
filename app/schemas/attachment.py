"""Attachment Pydantic v2 response schemas for images and PDF documents."""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, model_validator

if TYPE_CHECKING:
    from app.models.attachment import Attachment

AttachmentKind = Literal["image", "pdf"]


class AttachmentOut(BaseModel):
    """Public metadata representation of a user-uploaded image or PDF attachment."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    kind: AttachmentKind
    filename: str
    mime_type: str
    size_bytes: int
    width: int | None = None
    height: int | None = None
    page_count: int | None = None
    extracted_char_count: int = 0
    is_scanned: bool = False
    created_at: datetime

    @model_validator(mode="before")
    @classmethod
    def _derive_pdf_text_metrics(cls, data: Any) -> Any:
        """Compute ``extracted_char_count`` and ``is_scanned`` from ORM ``extracted_text``.

        WHY: ``Attachment`` stores ``extracted_text`` internally while public
        metadata exposes only character counts and scanned-PDF flags to keep
        message history payloads lightweight.
        """
        if isinstance(data, dict):
            if "extracted_text" in data and "extracted_char_count" not in data:
                text = data.get("extracted_text") or ""
                char_count = len(text)
                kind = data.get("kind")
                return {
                    **data,
                    "extracted_char_count": char_count,
                    "is_scanned": kind == "pdf" and char_count == 0,
                }
            return data

        if hasattr(data, "extracted_text"):
            text = getattr(data, "extracted_text", None) or ""
            char_count = len(text)
            kind = getattr(data, "kind", None)
            return {
                "id": data.id,
                "kind": kind,
                "filename": data.filename,
                "mime_type": data.mime_type,
                "size_bytes": data.size_bytes,
                "width": data.width,
                "height": data.height,
                "page_count": data.page_count,
                "extracted_char_count": char_count,
                "is_scanned": kind == "pdf" and char_count == 0,
                "created_at": data.created_at,
            }

        return data

    @classmethod
    def from_orm_model(cls, attachment: Attachment) -> AttachmentOut:
        """Construct an ``AttachmentOut`` DTO from an ``Attachment`` ORM instance."""
        return cls.model_validate(attachment)


class AttachmentTextOut(BaseModel):
    """Extracted text preview payload for an uploaded PDF attachment."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    page_count: int | None = None
    extracted_char_count: int
    is_scanned: bool
    extracted_text: str
