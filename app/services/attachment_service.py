"""Business logic for file attachment validation, processing, storage, and serving."""

from __future__ import annotations

import base64
import io
import logging
import uuid
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.config import Settings
from app.core.exceptions import NotFoundError, ValidationError
from app.models.attachment import Attachment
from app.repositories.attachment_repository import AttachmentRepository
from app.schemas.attachment import AttachmentKind, AttachmentOut, AttachmentTextOut
from app.services.transaction import CommitCallback, maybe_commit

logger = logging.getLogger(__name__)

_MAX_FILENAME_LENGTH = 255
_PDF_MAGIC_WINDOW = 64

_MAGIC_SIGNATURES: dict[str, tuple[AttachmentKind, str, str]] = {
    "PNG": ("image", "image/png", "png"),
    "JPEG": ("image", "image/jpeg", "jpg"),
    "WEBP": ("image", "image/webp", "webp"),
    "PDF": ("pdf", "application/pdf", "pdf"),
}


def _detect_magic_format(data: bytes) -> tuple[AttachmentKind, str, str]:
    """Identify attachment kind, canonical MIME, and extension from magic bytes.

    WHY: Never trust client-supplied ``Content-Type`` headers or filename
    extensions alone, which can spoof HTML/SVG/executables as safe media.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return _MAGIC_SIGNATURES["PNG"]
    if data.startswith(b"\xff\xd8\xff"):
        return _MAGIC_SIGNATURES["JPEG"]
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return _MAGIC_SIGNATURES["WEBP"]
    if data[:_PDF_MAGIC_WINDOW].lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"%PDF-"):
        return _MAGIC_SIGNATURES["PDF"]
    raise ValidationError(
        "Unsupported file type. Allowed formats: PNG, JPEG, WEBP, and PDF."
    )


def _sanitize_filename(raw_filename: str | None, *, fallback_ext: str) -> str:
    """Sanitize a client filename into a safe <=255-character display name."""
    if not raw_filename:
        return f"attachment.{fallback_ext}"
    segment = raw_filename.replace("\\", "/").split("/")[-1]
    cleaned = "".join(
        ch for ch in segment if ch >= " " and ord(ch) != 127 and ch not in {"/", "\\", "\x00"}
    ).strip(" .")
    if not cleaned or cleaned in {".", ".."}:
        return f"attachment.{fallback_ext}"
    if len(cleaned) <= _MAX_FILENAME_LENGTH:
        return cleaned
    stem, dot, suffix = cleaned.rpartition(".")
    if dot and stem and len(suffix) <= 16:
        max_stem = _MAX_FILENAME_LENGTH - len(suffix) - 1
        return f"{stem[:max_stem]}.{suffix}"
    return cleaned[:_MAX_FILENAME_LENGTH]


class AttachmentService:
    """Service handling upload validation, Pillow/pypdf extraction, storage, and serving."""

    def __init__(
        self,
        attachment_repo: AttachmentRepository,
        app_settings: Settings,
        *,
        commit: CommitCallback | None = None,
    ) -> None:
        """Initialize ``AttachmentService`` with repository, runtime config, and commit hook."""
        self._attachment_repo = attachment_repo
        self._app_settings = app_settings
        self._commit = commit

    def _storage_base_dir(self) -> Path:
        """Return the resolved root directory for stored attachment binaries."""
        return Path(self._app_settings.ATTACHMENT_STORAGE_DIR).resolve()

    def _resolve_storage_path(self, storage_key: str) -> Path:
        """Resolve ``storage_key`` inside ``ATTACHMENT_STORAGE_DIR`` guarding traversal."""
        base_dir = self._storage_base_dir()
        candidate = (base_dir / storage_key).resolve()
        if candidate == base_dir or not candidate.is_relative_to(base_dir):
            raise ValidationError("Invalid attachment storage path")
        return candidate

    def _delete_storage_file(self, storage_key: str) -> None:
        """Remove a stored attachment file from disk if present."""
        try:
            path = self._resolve_storage_path(storage_key)
            path.unlink(missing_ok=True)
        except ValidationError:
            logger.warning("Skipped deleting invalid storage_key=%r", storage_key)
        except OSError as exc:
            logger.warning("Failed removing attachment file %r: %s", storage_key, exc)

    def delete_storage_files(self, storage_keys: Sequence[str]) -> None:
        """Remove multiple stored attachment files from disk (best-effort cleanup)."""
        for key in storage_keys:
            self._delete_storage_file(key)

    def _extract_image_dimensions(
        self,
        data: bytes,
        *,
        expected_mime: str,
    ) -> tuple[int, int]:
        """Verify an image payload via Pillow and return EXIF-normalized ``(width, height)``."""
        expected_format = {
            "image/png": "PNG",
            "image/jpeg": "JPEG",
            "image/webp": "WEBP",
        }[expected_mime]

        try:
            with Image.open(io.BytesIO(data)) as verify_img:
                if verify_img.format != expected_format:
                    raise ValidationError("Image header does not match file format")
                verify_img.verify()

            # WHY: Pillow invalidates the Image instance after verify(), so reopen
            # cleanly to apply EXIF orientation and read effective dimensions.
            with Image.open(io.BytesIO(data)) as raw_img:
                transposed = ImageOps.exif_transpose(raw_img)
                width, height = transposed.size
        except ValidationError:
            raise
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            OSError,
            ValueError,
            SyntaxError,
        ) as exc:
            raise ValidationError("Invalid or corrupt image file") from exc

        if width <= 0 or height <= 0:
            raise ValidationError("Image dimensions must be positive")
        return int(width), int(height)

    def _extract_pdf_metadata(self, data: bytes) -> tuple[int, str]:
        """Parse a PDF via ``pypdf`` and return ``(page_count, bounded_extracted_text)``."""
        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise ValidationError("Encrypted or password-protected PDF files are not supported")
            page_count = len(reader.pages)
            if page_count <= 0:
                raise ValidationError("PDF document contains no pages")

            sections: list[str] = []
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    sections.append(f"--- Page {page_num} ---\n{page_text}")
        except ValidationError:
            raise
        except (PdfReadError, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise ValidationError("Invalid or corrupt PDF file") from exc

        extracted = "\n\n".join(sections)
        max_chars = max(0, self._app_settings.MAX_PDF_STORED_CHARS)
        if len(extracted) > max_chars:
            extracted = extracted[:max_chars]
        return page_count, extracted

    async def upload_attachment(
        self,
        user_id: uuid.UUID,
        *,
        filename: str | None,
        content_type: str | None,
        data: bytes,
    ) -> AttachmentOut:
        """Validate, process, store on disk, and persist a staged user attachment.

        Raises
        ------
        ValidationError
            If the payload is empty, exceeds ``MAX_ATTACHMENT_BYTES``, fails magic-byte
            checks, or is corrupt/encrypted.
        """
        _ = content_type  # Intentionally ignored: file identity comes strictly from magic bytes.
        if not data:
            raise ValidationError("Uploaded file is empty")
        if len(data) > self._app_settings.MAX_ATTACHMENT_BYTES:
            raise ValidationError(
                f"File size exceeds limit of {self._app_settings.MAX_ATTACHMENT_BYTES} bytes"
            )

        kind, mime_type, ext = _detect_magic_format(data)
        safe_filename = _sanitize_filename(filename, fallback_ext=ext)

        width: int | None = None
        height: int | None = None
        page_count: int | None = None
        extracted_text: str | None = None

        if kind == "image":
            width, height = self._extract_image_dimensions(data, expected_mime=mime_type)
        else:
            page_count, extracted_text = self._extract_pdf_metadata(data)

        attachment_id = uuid.uuid4()
        storage_key = f"{user_id}/{attachment_id}.{ext}"
        target_path = self._resolve_storage_path(storage_key)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        target_path.write_bytes(data)

        try:
            created = await self._attachment_repo.create(
                attachment_id=attachment_id,
                user_id=user_id,
                kind=kind,
                filename=safe_filename,
                mime_type=mime_type,
                size_bytes=len(data),
                storage_key=storage_key,
                width=width,
                height=height,
                page_count=page_count,
                extracted_text=extracted_text,
            )
            await maybe_commit(self._commit)
        except Exception:
            # WHY: Prevent orphaned binaries on disk if DB persistence fails.
            self._delete_storage_file(storage_key)
            raise

        logger.info(
            "Uploaded attachment att_id=%s user_id=%s kind=%s size=%s",
            created.id,
            user_id,
            kind,
            len(data),
        )
        return AttachmentOut.from_orm_model(created)

    async def get_attachment_content(
        self,
        user_id: uuid.UUID,
        attachment_id: uuid.UUID,
    ) -> tuple[Path, str, str]:
        """Return ``(file_path, mime_type, filename)`` for an owned attachment.

        Raises
        ------
        NotFoundError
            If the attachment does not exist, belongs to another user, or is missing on disk.
        """
        attachment = await self._attachment_repo.get_by_id_for_user(attachment_id, user_id)
        if attachment is None:
            raise NotFoundError("Attachment not found")

        file_path = self._resolve_storage_path(attachment.storage_key)
        if not file_path.is_file():
            raise NotFoundError("Attachment file not found")
        return file_path, attachment.mime_type, attachment.filename

    async def get_attachment_text(
        self,
        user_id: uuid.UUID,
        attachment_id: uuid.UUID,
    ) -> AttachmentTextOut:
        """Return extracted text metadata for an owned PDF attachment.

        Raises
        ------
        NotFoundError
            If the attachment does not exist or belongs to another user.
        ValidationError
            If the referenced attachment is not a PDF.
        """
        attachment = await self._attachment_repo.get_by_id_for_user(attachment_id, user_id)
        if attachment is None:
            raise NotFoundError("Attachment not found")
        if attachment.kind != "pdf":
            raise ValidationError("Extracted text preview is only available for PDF attachments")

        text = attachment.extracted_text or ""
        char_count = len(text)
        return AttachmentTextOut(
            id=attachment.id,
            filename=attachment.filename,
            page_count=attachment.page_count,
            extracted_char_count=char_count,
            is_scanned=char_count == 0,
            extracted_text=text,
        )

    async def delete_draft_attachment(
        self,
        user_id: uuid.UUID,
        attachment_id: uuid.UUID,
    ) -> None:
        """Delete an unlinked draft attachment from both PostgreSQL and disk.

        Raises
        ------
        NotFoundError
            If the attachment does not exist or belongs to another user.
        ValidationError
            If the attachment is already linked to a persisted message.
        """
        attachment = await self._attachment_repo.get_by_id_for_user(attachment_id, user_id)
        if attachment is None:
            raise NotFoundError("Attachment not found")
        if attachment.message_id is not None:
            raise ValidationError("Cannot delete an attachment already linked to a message")

        deleted = await self._attachment_repo.delete_for_user(attachment_id, user_id)
        if deleted is None:
            raise NotFoundError("Attachment not found")
        await maybe_commit(self._commit)
        self._delete_storage_file(deleted.storage_key)
        logger.info("Deleted draft attachment att_id=%s user_id=%s", attachment_id, user_id)

    def encode_image_for_vision(self, attachment: Attachment) -> str:
        """Resize an image attachment to ``IMAGE_VISION_MAX_EDGE_PX`` and return base64.

        Raises
        ------
        ValidationError
            If ``attachment`` is not an image or cannot be decoded.
        NotFoundError
            If the underlying binary file is missing from disk.
        """
        if attachment.kind != "image":
            raise ValidationError("Only image attachments can be encoded for vision")

        file_path = self._resolve_storage_path(attachment.storage_key)
        if not file_path.is_file():
            raise NotFoundError("Attachment file not found")

        max_edge = max(1, self._app_settings.IMAGE_VISION_MAX_EDGE_PX)
        try:
            with Image.open(file_path) as raw_img:
                img = ImageOps.exif_transpose(raw_img)
                if max(img.size) > max_edge:
                    img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                if attachment.mime_type == "image/jpeg":
                    if img.mode not in ("RGB", "L"):
                        img = img.convert("RGB")
                    img.save(buf, format="JPEG", quality=90)
                else:
                    if img.mode not in ("RGB", "RGBA", "L", "LA"):
                        img = img.convert("RGBA")
                    img.save(buf, format="PNG")
                return base64.b64encode(buf.getvalue()).decode("ascii")
        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            OSError,
            ValueError,
        ) as exc:
            raise ValidationError("Failed to encode image attachment for vision") from exc

    async def validate_and_prepare_for_send(
        self,
        user_id: uuid.UUID,
        attachment_ids: Sequence[uuid.UUID],
        *,
        conversation_id: uuid.UUID | None = None,
        edit_message_id: uuid.UUID | None = None,
    ) -> list[Attachment]:
        """Validate ownership, count limits, and binding eligibility for ``attachment_ids``.

        Raises
        ------
        ValidationError
            If more than ``MAX_ATTACHMENTS_PER_MESSAGE`` IDs are provided or any
            attachment is already bound to another message/conversation.
        NotFoundError
            If any attachment ID does not exist or belongs to another user.
        """
        unique_ids = list(dict.fromkeys(attachment_ids))
        if not unique_ids:
            return []

        max_per_message = max(1, self._app_settings.MAX_ATTACHMENTS_PER_MESSAGE)
        if len(unique_ids) > max_per_message:
            raise ValidationError(
                f"At most {max_per_message} attachments are allowed per message"
            )

        found = await self._attachment_repo.get_many_for_user(unique_ids, user_id)
        if len(found) != len(unique_ids):
            # WHY: Return 404 when any ID is missing or foreign to block ID enumeration.
            raise NotFoundError("Attachment not found")

        by_id = {att.id: att for att in found}
        ordered = [by_id[att_id] for att_id in unique_ids]
        for att in ordered:
            is_unlinked = att.message_id is None and (
                att.conversation_id is None
                or conversation_id is None
                or att.conversation_id == conversation_id
            )
            is_retained_on_edit = (
                edit_message_id is not None
                and att.message_id == edit_message_id
                and (
                    conversation_id is None
                    or att.conversation_id is None
                    or att.conversation_id == conversation_id
                )
            )
            if not (is_unlinked or is_retained_on_edit):
                raise ValidationError("Attachment is already linked to another message")
        return ordered

    async def prepare_for_truncation(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        min_sequence: int,
        *,
        retain_attachment_ids: Sequence[uuid.UUID] = (),
    ) -> list[str]:
        """Detach retained attachments and return storage keys of truncated ones.

        WHY: Unlinking retained attachments before ``truncate_from_sequence``
        prevents ``ON DELETE CASCADE`` from destroying files kept during Edit & Resend.
        """
        stale_keys = await self._attachment_repo.list_storage_keys_for_conversation_from_sequence(
            conversation_id,
            min_sequence,
            user_id=user_id,
            exclude_attachment_ids=retain_attachment_ids,
        )
        if retain_attachment_ids:
            await self._attachment_repo.unlink_from_message(
                retain_attachment_ids,
                user_id=user_id,
            )
        return stale_keys

    async def link_to_message(
        self,
        user_id: uuid.UUID,
        conversation_id: uuid.UUID,
        message_id: uuid.UUID,
        attachment_ids: Sequence[uuid.UUID],
    ) -> None:
        """Bind validated attachments to ``conversation_id`` and ``message_id``."""
        if not attachment_ids:
            return
        await self._attachment_repo.link_to_message(
            attachment_ids,
            user_id=user_id,
            conversation_id=conversation_id,
            message_id=message_id,
        )
