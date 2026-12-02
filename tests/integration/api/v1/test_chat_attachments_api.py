"""Integration tests for multimodal chat, edit/regenerate, export, and disk cleanup."""

from __future__ import annotations

import io
import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import asyncpg
import httpx
import pytest_asyncio
from fastapi import FastAPI
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from sqlalchemy import select, text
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
from app.models import Attachment, Base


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
    """Yield an ``httpx.AsyncClient`` backed by PostgreSQL, MockLLMProvider, and temp storage."""
    session_factory = async_sessionmaker(
        pg_engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autoflush=False,
    )
    test_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="chat-attachments-int-secret-32chars",
        LLM_PROVIDER="mock",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        RATE_LIMIT_ENABLED=False,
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


def _parse_sse_body(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse raw SSE response text into ``[(event_name, json_data), ...]``."""
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_raw = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:].strip()
            elif line.startswith("data: "):
                data_raw = line[6:].strip()
        if event_name:
            events.append((event_name, json.loads(data_raw)))
    return events


async def _register(
    client: httpx.AsyncClient,
    *,
    email: str,
    username: str,
) -> tuple[uuid.UUID, dict[str, str]]:
    """Register a user and return ``(user_id, auth_headers)``."""
    resp = await client.post(
        "/api/v1/auth/register",
        json={"email": email, "username": username, "password": "StrongPassword123!"},
    )
    assert resp.status_code == 201
    data = resp.json()
    return uuid.UUID(data["user"]["id"]), {"Authorization": f"Bearer {data['access_token']}"}


async def _create_conv(client: httpx.AsyncClient, headers: dict[str, str]) -> str:
    """Create a default conversation and return its UUID string."""
    resp = await client.post("/api/v1/conversations", headers=headers, json={})
    assert resp.status_code == 201
    return str(resp.json()["id"])


def _make_png(color: tuple[int, int, int] = (40, 120, 220)) -> bytes:
    """Generate valid PNG image bytes."""
    img = Image.new("RGB", (64, 48), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf(pages_text: list[str]) -> bytes:
    """Generate a valid multi-page PDF with selectable text."""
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


async def _upload(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    *,
    filename: str,
    content: bytes,
    mime_type: str,
) -> dict[str, Any]:
    """Upload a file via ``POST /api/v1/attachments`` and assert 201."""
    resp = await client.post(
        "/api/v1/attachments",
        headers=headers,
        files={"file": (filename, content, mime_type)},
    )
    assert resp.status_code == 201, resp.text
    return resp.json()


class TestChatAttachmentsIntegration:
    """End-to-end multimodal chat integration tests against PostgreSQL."""

    async def test_sse_and_followup_pdf_plus_sync_and_export(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Path],
    ) -> None:
        """Covers SSE PNG+PDF turn, Turn 2 PDF follow-up, Sync send, and .md/.json export."""
        client, _, _ = api_client
        _, headers = await _register(
            client,
            email="mm-sse@example.com",
            username="mmsse",
        )
        conv_id = await _create_conv(client, headers)

        png_att = await _upload(
            client,
            headers,
            filename="arch.png",
            content=_make_png(),
            mime_type="image/png",
        )
        pdf_att = await _upload(
            client,
            headers,
            filename="q4_metrics.pdf",
            content=_make_pdf(["Page one latency 42ms", "Page two throughput 900rps"]),
            mime_type="application/pdf",
        )

        # Turn 1 (SSE): PNG + multi-page PDF
        async with client.stream(
            "POST",
            f"/api/v1/conversations/{conv_id}/messages/stream",
            headers=headers,
            json={
                "content": "Inspect the image and metrics PDF",
                "attachment_ids": [png_att["id"], pdf_att["id"]],
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            events = _parse_sse_body((await stream_resp.aread()).decode("utf-8"))

        names = [n for n, _ in events]
        assert names[0] == "meta"
        assert names[-1] == "done"
        reply_1 = "".join(data["delta"] for name, data in events if name == "token")
        assert "I inspected the attached image(s) (1)" in reply_1
        assert "q4_metrics.pdf" in reply_1
        assert "latency 42ms" in reply_1

        # Verify GET /messages returns eager-loaded attachments on Turn 1 user message.
        msgs_resp = await client.get(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
        )
        assert msgs_resp.status_code == 200
        items = msgs_resp.json()["items"]
        assert len(items) == 2
        assert [a["filename"] for a in items[0]["attachments"]] == ["arch.png", "q4_metrics.pdf"]

        # Turn 2 (Sync): Follow-up referencing earlier PDF without new attachments.
        followup_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "What throughput was reported in the PDF?"},
        )
        assert followup_resp.status_code == 200
        followup_body = followup_resp.json()
        assert "q4_metrics.pdf" in followup_body["assistant_message"]["content"]
        assert "900rps" in followup_body["assistant_message"]["content"]

        # Turn 3 (Sync): New attachment directly on sync endpoint returns attachments on user_msg.
        png2 = await _upload(
            client,
            headers,
            filename="extra.png",
            content=_make_png((200, 50, 50)),
            mime_type="image/png",
        )
        sync_att_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "Check this second image", "attachment_ids": [png2["id"]]},
        )
        assert sync_att_resp.status_code == 200
        sync_data = sync_att_resp.json()
        assert [a["filename"] for a in sync_data["user_message"]["attachments"]] == ["extra.png"]
        assert "I inspected the attached image(s) (1)" in sync_data["assistant_message"]["content"]

        # Export .md and .json include attachment metadata.
        md_resp = await client.get(
            f"/api/v1/conversations/{conv_id}/export?format=md",
            headers=headers,
        )
        assert md_resp.status_code == 200
        assert "**Attachments:**" in md_resp.text
        assert "`arch.png`" in md_resp.text
        assert "`q4_metrics.pdf` (pdf," in md_resp.text
        assert "2 pages" in md_resp.text

        json_resp = await client.get(
            f"/api/v1/conversations/{conv_id}/export?format=json",
            headers=headers,
        )
        assert json_resp.status_code == 200
        exported_json = json_resp.json()
        first_atts = exported_json["messages"][0]["attachments"]
        assert [a["filename"] for a in first_atts] == ["arch.png", "q4_metrics.pdf"]
        assert first_atts[1]["page_count"] == 2

    async def test_attachment_only_auto_title_regenerate_and_edit_retention(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Path],
    ) -> None:
        """Attachment-only send auto-titles, regenerate keeps attachments, edit retains/cleans."""
        client, session_factory, storage_dir = api_client
        user_id, headers = await _register(
            client,
            email="edit-regen@example.com",
            username="editregen",
        )
        conv_id = await _create_conv(client, headers)

        img_keep = await _upload(
            client,
            headers,
            filename="diagram_v1.png",
            content=_make_png(),
            mime_type="image/png",
        )
        pdf_drop = await _upload(
            client,
            headers,
            filename="draft_drop.pdf",
            content=_make_pdf(["Old draft content"]),
            mime_type="application/pdf",
        )
        pdf_new = await _upload(
            client,
            headers,
            filename="final_spec.pdf",
            content=_make_pdf(["Final spec content"]),
            mime_type="application/pdf",
        )

        # Attachment-only turn (content="") -> 200 + auto-title derived from first attachment.
        turn1 = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={"content": "", "attachment_ids": [img_keep["id"], pdf_drop["id"]]},
        )
        assert turn1.status_code == 200
        t1_body = turn1.json()
        assert t1_body["conversation_title"] == "Image: diagram_v1.png (+1)"
        assert t1_body["user_message"]["content"] == ""
        assert [a["filename"] for a in t1_body["user_message"]["attachments"]] == [
            "diagram_v1.png",
            "draft_drop.pdf",
        ]
        user_msg_id = t1_body["user_message"]["id"]
        asst_msg_id = t1_body["assistant_message"]["id"]

        # Regenerate preserves Turn 1 attachments and replays them to LLM.
        regen = await client.post(
            f"/api/v1/conversations/{conv_id}/messages/{asst_msg_id}/regenerate",
            headers=headers,
            json={},
        )
        assert regen.status_code == 200
        regen_body = regen.json()
        assert [a["filename"] for a in regen_body["user_message"]["attachments"]] == [
            "diagram_v1.png",
            "draft_drop.pdf",
        ]
        assert "I inspected the attached image(s) (1)" in regen_body["assistant_message"]["content"]
        assert "draft_drop.pdf" in regen_body["assistant_message"]["content"]

        # Edit & Resend retaining img_keep, dropping pdf_drop, and adding pdf_new.
        dropped_disk_path = storage_dir / str(user_id) / f"{pdf_drop['id']}.pdf"
        kept_disk_path = storage_dir / str(user_id) / f"{img_keep['id']}.png"
        assert dropped_disk_path.is_file()
        assert kept_disk_path.is_file()

        edit_resp = await client.post(
            f"/api/v1/conversations/{conv_id}/messages",
            headers=headers,
            json={
                "content": "Updated edit prompt",
                "edit_message_id": user_msg_id,
                "attachment_ids": [img_keep["id"], pdf_new["id"]],
            },
        )
        assert edit_resp.status_code == 200
        edit_body = edit_resp.json()
        assert [a["filename"] for a in edit_body["user_message"]["attachments"]] == [
            "diagram_v1.png",
            "final_spec.pdf",
        ]
        assert "final_spec.pdf" in edit_body["assistant_message"]["content"]
        assert "draft_drop.pdf" not in edit_body["assistant_message"]["content"]

        # Dropped attachment must be removed from both disk and PostgreSQL; kept must remain.
        assert not dropped_disk_path.exists()
        assert kept_disk_path.is_file()
        async with session_factory() as session:
            dropped_row = await session.scalar(
                select(Attachment).where(Attachment.id == uuid.UUID(pdf_drop["id"]))
            )
            assert dropped_row is None

    async def test_cross_user_hijack_limit_rebind_and_conversation_delete_cleanup(
        self,
        api_client: tuple[httpx.AsyncClient, async_sessionmaker[AsyncSession], Path],
    ) -> None:
        """Enforces 404 cross-user hijack, 422 >4/rebind guards, and DELETE disk cleanup."""
        client, session_factory, storage_dir = api_client
        user_a, headers_a = await _register(client, email="ua@example.com", username="usera")
        _, headers_b = await _register(client, email="ub@example.com", username="userb")

        conv_a = await _create_conv(client, headers_a)
        conv_b = await _create_conv(client, headers_b)

        att_a = await _upload(
            client,
            headers_a,
            filename="secret.png",
            content=_make_png(),
            mime_type="image/png",
        )

        # User B attempting to attach User A's file -> 404 NotFoundError.
        hijack_resp = await client.post(
            f"/api/v1/conversations/{conv_b}/messages",
            headers=headers_b,
            json={"content": "Steal attachment", "attachment_ids": [att_a["id"]]},
        )
        assert hijack_resp.status_code == 404

        # >4 attachments -> 422 ValidationError.
        too_many_resp = await client.post(
            f"/api/v1/conversations/{conv_a}/messages",
            headers=headers_a,
            json={
                "content": "Too many",
                "attachment_ids": [str(uuid.uuid4()) for _ in range(5)],
            },
        )
        assert too_many_resp.status_code == 422

        # Bind att_a to conv_a turn 1.
        bound_resp = await client.post(
            f"/api/v1/conversations/{conv_a}/messages",
            headers=headers_a,
            json={"content": "Use secret image", "attachment_ids": [att_a["id"]]},
        )
        assert bound_resp.status_code == 200

        # Trying to bind the already-linked attachment to a new message -> 422.
        rebind_resp = await client.post(
            f"/api/v1/conversations/{conv_a}/messages",
            headers=headers_a,
            json={"content": "Reuse linked", "attachment_ids": [att_a["id"]]},
        )
        assert rebind_resp.status_code == 422

        disk_file = storage_dir / str(user_a) / f"{att_a['id']}.png"
        assert disk_file.is_file()

        # Deleting conversation removes DB attachment row AND disk file.
        del_resp = await client.delete(
            f"/api/v1/conversations/{conv_a}",
            headers=headers_a,
        )
        assert del_resp.status_code == 204
        assert not disk_file.exists()
        async with session_factory() as session:
            row = await session.scalar(
                select(Attachment).where(Attachment.id == uuid.UUID(att_a["id"]))
            )
            assert row is None
