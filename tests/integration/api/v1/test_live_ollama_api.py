"""Live Ollama integration smoke test against local ``gemma4:e2b``."""

from __future__ import annotations

import io
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.core.config import Settings, get_settings
from app.core.dependencies import get_llm_provider
from app.llm.ollama_provider import OllamaProvider
from tests.integration.api.v1.test_chat_stream_api import (
    _create_conversation,
    _parse_sse_body,
    _register_user,
    api_client,  # noqa: F401
    pg_engine,  # noqa: F401
)


@pytest.mark.live_ollama
async def test_live_ollama_gemma4_smoke_streaming_and_sync(
    api_client: tuple[httpx.AsyncClient, FastAPI],  # noqa: F811
) -> None:
    """Live smoke test against local Ollama ``gemma4:e2b`` (skips if offline)."""
    client, test_app = api_client
    live_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="live-ollama-smoke-test-secret-32chars",
        LLM_PROVIDER="ollama",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        OLLAMA_NUM_CTX=4096,
    )
    live_provider = OllamaProvider(settings=live_settings)
    available = await live_provider.list_models()
    if not any(m.available and m.name.startswith("gemma4:e2b") for m in available):
        pytest.skip("Local Ollama or gemma4:e2b is not available")

    test_app.dependency_overrides[get_llm_provider] = lambda: live_provider
    headers = await _register_user(client, email="live-ollama@example.com")
    conv_id = await _create_conversation(client, headers)

    async with client.stream(
        "POST",
        f"/api/v1/conversations/{conv_id}/messages/stream",
        headers=headers,
        json={"content": "Reply with exactly two words: Hello world"},
    ) as resp:
        assert resp.status_code == 200
        events = _parse_sse_body((await resp.aread()).decode("utf-8"))

    names = [name for name, _ in events]
    assert names[0] == "meta"
    assert "token" in names
    assert "choices" in names
    assert names[-1] == "done"
    assert events[-1][1]["usage"]["eval_tokens"] > 0


@pytest.mark.live_ollama
async def test_live_ollama_gemma4_sync_and_regenerate_stream(
    api_client: tuple[httpx.AsyncClient, FastAPI],  # noqa: F811
) -> None:
    """Live smoke test covering sync ``/messages`` and SSE ``/regenerate/stream``."""
    client, test_app = api_client
    live_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="live-ollama-sync-test-secret-32chars",
        LLM_PROVIDER="ollama",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        OLLAMA_NUM_CTX=4096,
    )
    live_provider = OllamaProvider(settings=live_settings)
    available = await live_provider.list_models()
    if not any(m.available and m.name.startswith("gemma4:e2b") for m in available):
        pytest.skip("Local Ollama or gemma4:e2b is not available")

    test_app.dependency_overrides[get_llm_provider] = lambda: live_provider
    headers = await _register_user(client, email="live-sync@example.com")
    conv_id = await _create_conversation(client, headers)

    sync_resp = await client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "Reply with one word: Pong"},
    )
    assert sync_resp.status_code == 200
    body = sync_resp.json()
    assert body["assistant_message"]["content"].strip()
    assert body["assistant_message"]["token_usage"]["eval_tokens"] > 0
    assistant_id = body["assistant_message"]["id"]

    async with client.stream(
        "POST",
        f"/api/v1/conversations/{conv_id}/messages/{assistant_id}/regenerate/stream",
        headers=headers,
        json={},
    ) as regen_resp:
        assert regen_resp.status_code == 200
        regen_events = _parse_sse_body((await regen_resp.aread()).decode("utf-8"))

    regen_names = [name for name, _ in regen_events]
    assert regen_names[0] == "meta"
    assert "token" in regen_names
    assert regen_names[-1] == "done"


@pytest.mark.live_ollama
async def test_live_ollama_gemma4_enable_thinking_toggle(
    api_client: tuple[httpx.AsyncClient, FastAPI],  # noqa: F811
) -> None:
    """Live smoke test verifying ``enable_thinking=True`` returns clean ``done``."""
    client, test_app = api_client
    live_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="live-ollama-think-test-secret-32chars",
        LLM_PROVIDER="ollama",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        OLLAMA_NUM_CTX=4096,
    )
    live_provider = OllamaProvider(settings=live_settings)
    available = await live_provider.list_models()
    if not any(m.available and m.name.startswith("gemma4:e2b") for m in available):
        pytest.skip("Local Ollama or gemma4:e2b is not available")

    test_app.dependency_overrides[get_llm_provider] = lambda: live_provider
    headers = await _register_user(client, email="live-think@example.com")
    await client.patch(
        "/api/v1/settings",
        headers=headers,
        json={"enable_thinking": True},
    )
    conv_id = await _create_conversation(client, headers)

    sync_resp = await client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "What is 2 + 2? Answer concisely."},
    )
    assert sync_resp.status_code == 200
    assistant = sync_resp.json()["assistant_message"]
    assert "4" in assistant["content"] or assistant["content"].strip()
    assert assistant["token_usage"]["ttft_ms"] >= 0


@pytest.mark.live_ollama
async def test_live_ollama_gemma4_multimodal_vision_and_pdf(
    api_client: tuple[httpx.AsyncClient, FastAPI],  # noqa: F811
    tmp_path: Path,
) -> None:
    """Live multimodal smoke test sending a PNG image and PDF to ``gemma4:e2b``."""
    client, test_app = api_client
    live_settings = Settings(
        APP_ENV="test",
        JWT_SECRET_KEY="live-ollama-mm-test-secret-32-chars",
        LLM_PROVIDER="ollama",
        OLLAMA_DEFAULT_MODEL="gemma4:e2b",
        OLLAMA_NUM_CTX=4096,
        ATTACHMENT_STORAGE_DIR=str(tmp_path),
    )
    live_provider = OllamaProvider(settings=live_settings)
    available = await live_provider.list_models()
    if not any(m.available and m.name.startswith("gemma4:e2b") for m in available):
        pytest.skip("Local Ollama or gemma4:e2b is not available")

    test_app.dependency_overrides[get_llm_provider] = lambda: live_provider
    test_app.dependency_overrides[get_settings] = lambda: live_settings
    headers = await _register_user(client, email="live-mm@example.com")
    conv_id = await _create_conversation(client, headers)

    # Create a distinct bright-red PNG image and a PDF with a known keyword.
    img = Image.new("RGB", (128, 128), color=(220, 30, 30))
    ImageDraw.Draw(img).rectangle([32, 32, 96, 96], fill=(255, 255, 255))
    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")

    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)
    page = writer.add_blank_page(width=300, height=200)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 100 Td (Project Apollo budget is 42000 USD.) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    pdf_buf = io.BytesIO()
    writer.write(pdf_buf)

    img_up = await client.post(
        "/api/v1/attachments",
        headers=headers,
        files={"file": ("square.png", img_buf.getvalue(), "image/png")},
    )
    assert img_up.status_code == 201
    pdf_up = await client.post(
        "/api/v1/attachments",
        headers=headers,
        files={"file": ("apollo.pdf", pdf_buf.getvalue(), "application/pdf")},
    )
    assert pdf_up.status_code == 201

    resp = await client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        headers=headers,
        json={
            "content": "What color is the border of the image and what is the Apollo budget?",
            "attachment_ids": [img_up.json()["id"], pdf_up.json()["id"]],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    reply = body["assistant_message"]["content"]
    assert reply.strip()
    assert len(body["user_message"]["attachments"]) == 2
    assert "42" in reply or "apollo" in reply.lower() or "red" in reply.lower()
