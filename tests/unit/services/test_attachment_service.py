"""Unit tests for attachment schemas, repository, and ``AttachmentService``."""

from __future__ import annotations

import base64
import io
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from PIL import Image
from pydantic import ValidationError as PydanticValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import event, text
from sqlalchemy.dialects import sqlite
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.schema import CreateIndex, CreateTable

from app.core.config import Settings
from app.core.exceptions import NotFoundError, ValidationError
from app.models import Base, Conversation, Message, User
from app.repositories.attachment_repository import AttachmentRepository
from app.schemas.attachment import AttachmentOut
from app.schemas.message import MessageOut, SendMessageRequest
from app.services.attachment_service import AttachmentService


def _make_image_bytes(
    fmt: str,
    size: tuple[int, int] = (32, 24),
    *,
    exif_orientation: int | None = None,
) -> bytes:
    """Create in-memory PNG/JPEG/WEBP image bytes with optional EXIF orientation."""
    img = Image.new("RGB", size, color=(20, 120, 220))
    buf = io.BytesIO()
    if exif_orientation is not None and fmt == "JPEG":
        exif = img.getexif()
        exif[274] = exif_orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def _make_text_pdf_bytes(pages_text: list[str], *, encrypt_password: str | None = None) -> bytes:
    """Create a valid PDF document with extractable per-page text (or blank pages)."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)
    for page_text in pages_text:
        page = writer.add_blank_page(width=300, height=200)
        if page_text:
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            stream = DecodedStreamObject()
            escaped = (
                page_text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            )
            stream.set_data(f"BT /F1 12 Tf 10 100 Td ({escaped}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if encrypt_password is not None:
        writer.encrypt(encrypt_password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


async def _create_sqlite_schema(engine: AsyncEngine) -> None:
    """Create all ORM tables in SQLite with clock_timestamp rewritten for unit tests."""
    sqlite_dialect = sqlite.dialect()
    async with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            ddl = str(CreateTable(table).compile(dialect=sqlite_dialect)).replace(
                "DEFAULT (clock_timestamp())",
                "DEFAULT CURRENT_TIMESTAMP",
            )
            await conn.execute(text(ddl))
            for index in table.indexes:
                if table.name == "conversations":
                    continue
                index_ddl = str(CreateIndex(index).compile(dialect=sqlite_dialect))
                await conn.execute(text(index_ddl))


@pytest_asyncio.fixture
async def db_session() -> AsyncIterator[AsyncSession]:
    """Provide an isolated in-memory SQLite ``AsyncSession`` with FK cascades on."""
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_conn: object, _record: object) -> None:
        cursor = dbapi_conn.cursor()  # type: ignore[attr-defined]
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    await _create_sqlite_schema(engine)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    try:
        async with factory() as session:
            yield session
    finally:
        await engine.dispose()


async def _seed_user(session: AsyncSession, email_prefix: str = "u") -> User:
    """Persist and return a test ``User``."""
    user = User(
        email=f"{email_prefix}-{uuid.uuid4()}@example.com",
        username=email_prefix,
        hashed_password="hashed-password",
    )
    session.add(user)
    await session.flush()
    return user


class TestAttachmentSchemas:
    """Verify ``AttachmentOut`` metrics and ``SendMessageRequest`` attachment rules."""

    def test_attachment_out_metrics_for_image_text_pdf_and_scanned_pdf(self) -> None:
        """``AttachmentOut`` computes ``extracted_char_count`` and ``is_scanned`` cleanly."""
        now = datetime.now(UTC)
        img_obj = SimpleNamespace(
            id=uuid.uuid4(),
            kind="image",
            filename="pic.png",
            mime_type="image/png",
            size_bytes=123,
            width=100,
            height=80,
            page_count=None,
            extracted_text=None,
            created_at=now,
        )
        img_out = AttachmentOut.from_orm_model(img_obj)  # type: ignore[arg-type]
        assert img_out.extracted_char_count == 0
        assert img_out.is_scanned is False

        pdf_text_obj = SimpleNamespace(
            id=uuid.uuid4(),
            kind="pdf",
            filename="doc.pdf",
            mime_type="application/pdf",
            size_bytes=456,
            width=None,
            height=None,
            page_count=2,
            extracted_text="Page 1 text",
            created_at=now,
        )
        pdf_out = AttachmentOut.model_validate(pdf_text_obj)
        assert pdf_out.extracted_char_count == len("Page 1 text")
        assert pdf_out.is_scanned is False

        scanned_obj = SimpleNamespace(
            id=uuid.uuid4(),
            kind="pdf",
            filename="scan.pdf",
            mime_type="application/pdf",
            size_bytes=789,
            width=None,
            height=None,
            page_count=1,
            extracted_text="",
            created_at=now,
        )
        scanned_out = AttachmentOut.model_validate(scanned_obj)
        assert scanned_out.extracted_char_count == 0
        assert scanned_out.is_scanned is True

        # Round-tripping serialized JSON preserves computed metrics.
        roundtrip = AttachmentOut.model_validate(scanned_out.model_dump(mode="json"))
        assert roundtrip.is_scanned is True
        assert roundtrip.extracted_char_count == 0

    def test_send_message_request_allows_empty_content_only_with_attachments(self) -> None:
        """``SendMessageRequest`` requires text unless ``attachment_ids`` is non-empty."""
        att_id = uuid.uuid4()
        attachment_only = SendMessageRequest(content="   ", attachment_ids=[att_id])
        assert attachment_only.content == ""
        assert attachment_only.attachment_ids == [att_id]

        with pytest.raises(PydanticValidationError):
            SendMessageRequest(content="   ", attachment_ids=[])

        with pytest.raises(PydanticValidationError):
            SendMessageRequest(content="ok", attachment_ids=[uuid.uuid4() for _ in range(5)])

        msg = Message(
            id=uuid.uuid4(),
            conversation_id=uuid.uuid4(),
            sequence=1,
            role="user",
            content="",
            created_at=datetime.now(UTC),
        )
        msg_out = MessageOut.model_validate(msg)
        assert msg_out.attachments == []
        assert msg_out.is_stopped is False


class TestAttachmentService:
    """Verify validation, Pillow/pypdf processing, storage safety, and ownership."""

    def _build_service(
        self,
        session: AsyncSession,
        tmp_path: Path,
        *,
        max_bytes: int = 10 * 1024 * 1024,
        max_pdf_chars: int = 40000,
        max_edge_px: int = 1024,
    ) -> AttachmentService:
        """Construct an ``AttachmentService`` wired to an in-memory DB and temp storage."""
        settings = Settings(
            APP_ENV="test",
            ATTACHMENT_STORAGE_DIR=str(tmp_path),
            MAX_ATTACHMENT_BYTES=max_bytes,
            MAX_PDF_STORED_CHARS=max_pdf_chars,
            IMAGE_VISION_MAX_EDGE_PX=max_edge_px,
        )
        return AttachmentService(
            attachment_repo=AttachmentRepository(session),
            app_settings=settings,
            commit=session.commit,
        )

    async def test_rejects_empty_oversized_and_spoofed_files(
        self,
        db_session: AsyncSession,
        tmp_path: Path,
    ) -> None:
        """Empty, >limit, and magic-byte spoofed payloads raise ``ValidationError``."""
        user = await _seed_user(db_session)
        service = self._build_service(db_session, tmp_path, max_bytes=200)

        with pytest.raises(ValidationError, match="empty"):
            await service.upload_attachment(
                user.id,
                filename="empty.png",
                content_type="image/png",
                data=b"",
            )

        with pytest.raises(ValidationError, match="exceeds limit"):
            await service.upload_attachment(
                user.id,
                filename="big.png",
                content_type="image/png",
                data=b"\x89PNG\r\n\x1a\n" + b"0" * 201,
            )

        for filename, content_type, payload in [
            ("evil.png", "image/png", b"<svg onload=alert(1)></svg>"),
            ("evil.jpg", "image/jpeg", b"<html><body>not an image</body></html>"),
            ("evil.pdf", "application/pdf", b"plain text pretending to be pdf"),
        ]:
            with pytest.raises(ValidationError, match="Unsupported file type"):
                await service.upload_attachment(
                    user.id,
                    filename=filename,
                    content_type=content_type,
                    data=payload,
                )

    async def test_rejects_corrupt_image_and_corrupt_or_encrypted_pdf(
        self,
        db_session: AsyncSession,
        tmp_path: Path,
    ) -> None:
        """Corrupt images/PDFs and password-encrypted PDFs fail with ``ValidationError``."""
        user = await _seed_user(db_session)
        service = self._build_service(db_session, tmp_path)

        with pytest.raises(ValidationError, match="corrupt image"):
            await service.upload_attachment(
                user.id,
                filename="broken.png",
                content_type="image/png",
                data=b"\x89PNG\r\n\x1a\nnot-a-real-png-body",
            )

        with pytest.raises(ValidationError, match="corrupt PDF"):
            await service.upload_attachment(
                user.id,
                filename="broken.pdf",
                content_type="application/pdf",
                data=b"%PDF-1.7\ncorrupted-xref-table",
            )

        encrypted_pdf = _make_text_pdf_bytes(["Secret"], encrypt_password="pass")
        with pytest.raises(ValidationError, match="Encrypted"):
            await service.upload_attachment(
                user.id,
                filename="locked.pdf",
                content_type="application/pdf",
                data=encrypted_pdf,
            )

    async def test_image_exif_transpose_sanitization_and_vision_resize(
        self,
        db_session: AsyncSession,
        tmp_path: Path,
    ) -> None:
        """Uploads apply EXIF orientation, sanitize filenames, and resize to <=1024px."""
        user = await _seed_user(db_session)
        service = self._build_service(db_session, tmp_path, max_edge_px=1024)

        # Orientation 6 swaps 2400x1200 raw pixels to effective 1200x2400 dimensions.
        jpeg_bytes = _make_image_bytes("JPEG", size=(2400, 1200), exif_orientation=6)
        uploaded = await service.upload_attachment(
            user.id,
            filename=r"../../C:\fakepath\dir\my\..\diagram" + "\x01.jpg",
            content_type="application/octet-stream",
            data=jpeg_bytes,
        )
        assert uploaded.kind == "image"
        assert uploaded.mime_type == "image/jpeg"
        assert uploaded.width == 1200
        assert uploaded.height == 2400
        assert "/" not in uploaded.filename and "\\" not in uploaded.filename
        assert "\x01" not in uploaded.filename

        orm_att = await AttachmentRepository(db_session).get_by_id_for_user(
            uploaded.id,
            user.id,
        )
        assert orm_att is not None
        encoded_b64 = service.encode_image_for_vision(orm_att)
        decoded_bytes = base64.b64decode(encoded_b64)
        with Image.open(io.BytesIO(decoded_bytes)) as resized_img:
            assert max(resized_img.size) == 1024
            assert resized_img.size == (512, 1024)

    async def test_pdf_multipage_extraction_truncation_and_scanned_flag(
        self,
        db_session: AsyncSession,
        tmp_path: Path,
    ) -> None:
        """Extracts multi-page PDF text, enforces char cap, and flags scanned PDFs."""
        user = await _seed_user(db_session)
        service = self._build_service(db_session, tmp_path, max_pdf_chars=45)

        pdf_bytes = _make_text_pdf_bytes(["Alpha page one text", "Beta page two text"])
        out = await service.upload_attachment(
            user.id,
            filename="architecture.pdf",
            content_type="application/pdf",
            data=pdf_bytes,
        )
        assert out.kind == "pdf"
        assert out.page_count == 2
        assert out.extracted_char_count == 45
        assert out.is_scanned is False

        text_out = await service.get_attachment_text(user.id, out.id)
        assert text_out.page_count == 2
        assert text_out.extracted_char_count == 45
        assert text_out.extracted_text.startswith("--- Page 1 ---\nAlpha")
        assert len(text_out.extracted_text) == 45

        scanned_bytes = _make_text_pdf_bytes(["", ""])
        scanned_out = await service.upload_attachment(
            user.id,
            filename="scanned.pdf",
            content_type="application/pdf",
            data=scanned_bytes,
        )
        assert scanned_out.page_count == 2
        assert scanned_out.extracted_char_count == 0
        assert scanned_out.is_scanned is True

        scanned_text = await service.get_attachment_text(user.id, scanned_out.id)
        assert scanned_text.is_scanned is True
        assert scanned_text.extracted_text == ""

    async def test_ownership_isolation_draft_delete_and_bound_guard(
        self,
        db_session: AsyncSession,
        tmp_path: Path,
    ) -> None:
        """Cross-user access returns 404, draft delete cleans disk, bound delete fails 422."""
        owner = await _seed_user(db_session, "owner")
        other = await _seed_user(db_session, "other")
        service = self._build_service(db_session, tmp_path)
        repo = AttachmentRepository(db_session)

        png_bytes = _make_image_bytes("PNG", size=(20, 20))
        uploaded = await service.upload_attachment(
            owner.id,
            filename="draft.png",
            content_type="image/png",
            data=png_bytes,
        )

        # Cross-user content, text, and delete all raise NotFoundError (404).
        with pytest.raises(NotFoundError):
            await service.get_attachment_content(other.id, uploaded.id)
        with pytest.raises(NotFoundError):
            await service.get_attachment_text(other.id, uploaded.id)
        with pytest.raises(NotFoundError):
            await service.delete_draft_attachment(other.id, uploaded.id)

        # Non-PDF attachment rejects /text with ValidationError (422).
        with pytest.raises(ValidationError, match="PDF"):
            await service.get_attachment_text(owner.id, uploaded.id)

        path, mime_type, filename = await service.get_attachment_content(owner.id, uploaded.id)
        assert path.is_file()
        assert mime_type == "image/png"
        assert filename == "draft.png"

        await service.delete_draft_attachment(owner.id, uploaded.id)
        assert not path.exists()
        assert await repo.get_by_id_for_user(uploaded.id, owner.id) is None

        # Linked attachment cannot be deleted via draft endpoint.
        conv = Conversation(user_id=owner.id, title="Thread", model="gemma4:e2b")
        db_session.add(conv)
        await db_session.flush()
        msg = Message(conversation_id=conv.id, sequence=1, role="user", content="Hi")
        db_session.add(msg)
        await db_session.flush()

        linked_out = await service.upload_attachment(
            owner.id,
            filename="linked.png",
            content_type="image/png",
            data=png_bytes,
        )
        await repo.link_to_message(
            [linked_out.id],
            user_id=owner.id,
            conversation_id=conv.id,
            message_id=msg.id,
        )
        assert await repo.list_storage_keys_for_conversation(conv.id, owner.id) == [
            f"{owner.id}/{linked_out.id}.png"
        ]
        assert len(await repo.get_many_for_user([linked_out.id], owner.id)) == 1
        assert await repo.get_many_for_user([linked_out.id], other.id) == []

        with pytest.raises(ValidationError, match="already linked"):
            await service.delete_draft_attachment(owner.id, linked_out.id)

    async def test_validate_and_prepare_for_send_and_truncation_retention(
        self,
        db_session: AsyncSession,
        tmp_path: Path,
    ) -> None:
        """Validates ownership/limits/edit-retention and preserves kept attachments on truncate."""
        owner = await _seed_user(db_session, "sender")
        other = await _seed_user(db_session, "stranger")
        service = self._build_service(db_session, tmp_path)
        repo = AttachmentRepository(db_session)

        conv = Conversation(user_id=owner.id, title="Thread", model="gemma4:e2b")
        db_session.add(conv)
        await db_session.flush()
        msg1 = Message(conversation_id=conv.id, sequence=1, role="user", content="Turn 1")
        msg2 = Message(conversation_id=conv.id, sequence=2, role="user", content="Turn 2")
        db_session.add_all([msg1, msg2])
        await db_session.flush()

        png_bytes = _make_image_bytes("PNG", size=(20, 20))
        a1 = await service.upload_attachment(
            owner.id, filename="a1.png", content_type="image/png", data=png_bytes
        )
        a2 = await service.upload_attachment(
            owner.id, filename="a2.png", content_type="image/png", data=png_bytes
        )
        a3 = await service.upload_attachment(
            owner.id, filename="a3.png", content_type="image/png", data=png_bytes
        )
        foreign = await service.upload_attachment(
            other.id, filename="foreign.png", content_type="image/png", data=png_bytes
        )

        # Deduplicates preserving order and validates unlinked drafts.
        validated = await service.validate_and_prepare_for_send(
            owner.id,
            [a1.id, a1.id, a2.id],
            conversation_id=conv.id,
        )
        assert [att.id for att in validated] == [a1.id, a2.id]

        # Foreign or missing ID raises NotFoundError (404).
        with pytest.raises(NotFoundError):
            await service.validate_and_prepare_for_send(owner.id, [foreign.id])

        # > MAX_ATTACHMENTS_PER_MESSAGE raises ValidationError (422).
        extra = [uuid.uuid4() for _ in range(5)]
        with pytest.raises(ValidationError, match="At most"):
            await service.validate_and_prepare_for_send(owner.id, extra)

        # Link a1 & a2 to msg1, a3 to msg2.
        await service.link_to_message(owner.id, conv.id, msg1.id, [a1.id, a2.id])
        await service.link_to_message(owner.id, conv.id, msg2.id, [a3.id])

        # Cannot re-bind an attachment linked to another message.
        with pytest.raises(ValidationError, match="already linked"):
            await service.validate_and_prepare_for_send(
                owner.id,
                [a1.id],
                conversation_id=conv.id,
                edit_message_id=msg2.id,
            )

        # Editing msg1 while retaining a1 unlinks a1 and returns keys for a2 + a3.
        retained = await service.validate_and_prepare_for_send(
            owner.id,
            [a1.id],
            conversation_id=conv.id,
            edit_message_id=msg1.id,
        )
        assert [att.id for att in retained] == [a1.id]

        stale_keys = await service.prepare_for_truncation(
            owner.id,
            conv.id,
            msg1.sequence,
            retain_attachment_ids=[a1.id],
        )
        assert sorted(stale_keys) == sorted(
            [f"{owner.id}/{a2.id}.png", f"{owner.id}/{a3.id}.png"]
        )
        refreshed_a1 = await repo.get_by_id_for_user(a1.id, owner.id)
        assert refreshed_a1 is not None and refreshed_a1.message_id is None
