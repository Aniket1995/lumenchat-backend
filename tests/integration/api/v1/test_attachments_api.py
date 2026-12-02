"""End-to-end integration tests for ``/api/v1/attachments`` endpoints."""

from __future__ import annotations

import io
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import Settings, get_settings
from app.core.security import InMemoryTokenRevocationStore, get_token_revocation_store
from app.db.session import get_db_session
from app.main import create_app
from app.models import Base, Conversation, Message
from app.repositories.attachment_repository import AttachmentRepository


def _test_db_urls() -> tuple[str, str, str]:
    """Derive test database URL and admin DSN from configured ``DATABASE_URL``."""
    base_url = get_settings().DATABASE_URL
    parsed = urlparse(base_url)
    test_db_name = f"{parsed.path.lstrip('/')}_test"
    test_url = parsed._replace(path=f"/{test_db_name}").geturl()
    admin_dsn = parsed._replace(scheme="postgresql", path="/postgres").geturl()
    return test_url, admin_dsn, test_db_name


async def _ensure_test_database_exists() -> str:
    """Create the ``*_test`` database if absent and return its asyncpg URL."""
    test_url, admin_dsn, test_db_name = _test_db_urls()
    conn = await asyncpg.connect(admin_dsn)
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1",
            test_db_name,
        )
        if not exists:
            await conn.execute(f'CREATE DATABASE "{test_db_name}"')
    finally:
        await conn.close()
    return test_url


@pytest_asyncio.fixture
async def pg_engine() -> AsyncIterator[AsyncEngine]:
    """Create clean schema in ``chatgpt_clone_test`` for the test module."""
    test_url = await _ensure_test_database_exists()
    engine = create_async_engine(test_url, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    try:
        yield engine
    finally:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.drop_all)
        await engine.dispose()


@pytest_asyncio.fixture
async def api_client(
    pg_engine: AsyncEngine,
    tmp_path: Path,
) -> AsyncIterator[tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Path]]:
    """Yield an ``httpx.AsyncClient`` wired to PostgreSQL test session and temp storage."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="attachments-integration-secret-32c",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        ATTACHMENT_STORAGE_DIR=str(tmp_path),
    )
    revocation_store = InMemoryTokenRevocationStore()

    async def _override_db_session() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    test_app: FastAPI = create_app(settings=test_settings)
    test_app.dependency_overrides[get_db_session] = _override_db_session
    test_app.dependency_overrides[get_settings] = lambda: test_settings
    test_app.dependency_overrides[get_token_revocation_store] = lambda: revocation_store

    transport = httpx.ASGITransport(app=test_app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            yield client, session_factory, tmp_path
    finally:
        test_app.dependency_overrides.clear()
        async with pg_engine.begin() as conn:
            await conn.execute(
                text(
                    "TRUNCATE TABLE attachments, messages, conversations, user_settings, users "
                    "RESTART IDENTITY CASCADE"
                )
            )


async def _register_and_auth_headers(
    client: httpx.AsyncClient,
    *,
    email: str,
    username: str,
) -> tuple[uuid.UUID, dict[str, str]]:
    """Register a test user and return ``(user_id, Authorization headers)``."""
    response = await client.post(
        "/api/v1/auth/register",
        json={
            "email": email,
            "username": username,
            "password": "StrongPassword123!",
        },
    )
    assert response.status_code == 201
    body = response.json()
    return uuid.UUID(body["user"]["id"]), {
        "Authorization": f"Bearer {body['access_token']}",
    }


def _make_image(fmt: str, size: tuple[int, int] = (40, 30)) -> bytes:
    """Create valid PNG/JPEG/WEBP bytes via Pillow."""
    img = Image.new("RGB", size, color=(50, 160, 90))
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _make_pdf(pages_text: list[str]) -> bytes:
    """Create a valid PDF document with extractable text on each page."""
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
            stream.set_data(f"BT /F1 12 Tf 10 100 Td ({page_text}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestAttachmentsAPIIntegration:
    """Integration tests covering upload, content serving, PDF text, and deletion."""

    async def test_unauthenticated_requests_return_401(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Path],
    ) -> None:
        """All ``/api/v1/attachments`` endpoints require a valid Bearer JWT."""
        client, _, _ = api_client
        att_id = uuid.uuid4()

        upload_resp = await client.post(
            "/api/v1/attachments",
            files={"file": ("test.png", _make_image("PNG"), "image/png")},
        )
        assert upload_resp.status_code == 401
        assert (await client.get(f"/api/v1/attachments/{att_id}/content")).status_code == 401
        assert (await client.get(f"/api/v1/attachments/{att_id}/text")).status_code == 401
        assert (await client.delete(f"/api/v1/attachments/{att_id}")).status_code == 401

    async def test_upload_png_jpeg_webp_and_invalid_mime_422(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Path],
    ) -> None:
        """Valid images return 201 with dimensions; spoofed/invalid files return 422."""
        client, _, _ = api_client
        _, headers = await _register_and_auth_headers(
            client,
            email="images@example.com",
            username="ImagesUser",
        )

        for filename, fmt, expected_mime in [
            ("diagram.png", "PNG", "image/png"),
            ("photo.jpg", "JPEG", "image/jpeg"),
            ("render.webp", "WEBP", "image/webp"),
        ]:
            raw = _make_image(fmt, size=(64, 48))
            resp = await client.post(
                "/api/v1/attachments",
                headers=headers,
                files={"file": (filename, raw, expected_mime)},
            )
            assert resp.status_code == 201
            data = resp.json()
            assert data["kind"] == "image"
            assert data["mime_type"] == expected_mime
            assert data["width"] == 64
            assert data["height"] == 48
            assert data["is_scanned"] is False
            assert data["extracted_char_count"] == 0

            content_resp = await client.get(
                f"/api/v1/attachments/{data['id']}/content",
                headers=headers,
            )
            assert content_resp.status_code == 200
            assert content_resp.content == raw
            assert content_resp.headers["content-type"] == expected_mime
            assert content_resp.headers["x-content-type-options"] == "nosniff"
            assert content_resp.headers["cache-control"] == "private, max-age=3600"
            assert f'inline; filename="{filename}"' in content_resp.headers["content-disposition"]

            # Image attachments reject /text with 422.
            text_resp = await client.get(
                f"/api/v1/attachments/{data['id']}/text",
                headers=headers,
            )
            assert text_resp.status_code == 422

        # Spoofed SVG/HTML disguised as image/png returns 422.
        spoofed = await client.post(
            "/api/v1/attachments",
            headers=headers,
            files={"file": ("evil.png", b"<svg><script>alert(1)</script></svg>", "image/png")},
        )
        assert spoofed.status_code == 422

    async def test_pdf_upload_text_preview_cross_user_404_and_draft_delete(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Path],
    ) -> None:
        """Multi-page PDF extraction, IDOR 404 isolation, draft delete, and linked guard."""
        client, session_factory, storage_dir = api_client
        alice_id, alice_headers = await _register_and_auth_headers(
            client,
            email="alice-att@example.com",
            username="Alice",
        )
        _, bob_headers = await _register_and_auth_headers(
            client,
            email="bob-att@example.com",
            username="Bob",
        )

        pdf_bytes = _make_pdf(["Page One Report", "Page Two Appendix"])
        upload_resp = await client.post(
            "/api/v1/attachments",
            headers=alice_headers,
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload_resp.status_code == 201
        pdf_meta = upload_resp.json()
        att_id = pdf_meta["id"]
        assert pdf_meta["kind"] == "pdf"
        assert pdf_meta["page_count"] == 2
        assert pdf_meta["extracted_char_count"] > 0
        assert pdf_meta["is_scanned"] is False

        text_resp = await client.get(
            f"/api/v1/attachments/{att_id}/text",
            headers=alice_headers,
        )
        assert text_resp.status_code == 200
        text_body = text_resp.json()
        assert text_body["page_count"] == 2
        assert "--- Page 1 ---" in text_body["extracted_text"]
        assert "Page One Report" in text_body["extracted_text"]
        assert "Page Two Appendix" in text_body["extracted_text"]

        # Bob cannot read content, read text, or delete Alice's attachment (all 404).
        assert (
            await client.get(f"/api/v1/attachments/{att_id}/content", headers=bob_headers)
        ).status_code == 404
        assert (
            await client.get(f"/api/v1/attachments/{att_id}/text", headers=bob_headers)
        ).status_code == 404
        assert (
            await client.delete(f"/api/v1/attachments/{att_id}", headers=bob_headers)
        ).status_code == 404

        # Alice deletes her draft attachment -> 204, disk binary removed, subsequent GET -> 404.
        stored_file = storage_dir / str(alice_id) / f"{att_id}.pdf"
        assert stored_file.is_file()
        del_resp = await client.delete(
            f"/api/v1/attachments/{att_id}",
            headers=alice_headers,
        )
        assert del_resp.status_code == 204
        assert not stored_file.exists()
        assert (
            await client.get(f"/api/v1/attachments/{att_id}/content", headers=alice_headers)
        ).status_code == 404

        # Linked attachment cannot be deleted via DELETE /attachments/{id} -> 422.
        img_resp = await client.post(
            "/api/v1/attachments",
            headers=alice_headers,
            files={"file": ("bound.png", _make_image("PNG"), "image/png")},
        )
        assert img_resp.status_code == 201
        bound_id = uuid.UUID(img_resp.json()["id"])

        async with session_factory() as session:
            conv = Conversation(user_id=alice_id, title="Bound Thread", model="gemma4:e2b")
            session.add(conv)
            await session.flush()
            msg = Message(conversation_id=conv.id, sequence=1, role="user", content="See image")
            session.add(msg)
            await session.flush()
            await AttachmentRepository(session).link_to_message(
                [bound_id],
                user_id=alice_id,
                conversation_id=conv.id,
                message_id=msg.id,
            )
            await session.commit()

        bound_del = await client.delete(
            f"/api/v1/attachments/{bound_id}",
            headers=alice_headers,
        )
        assert bound_del.status_code == 422
