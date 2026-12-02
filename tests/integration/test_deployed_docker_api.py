"""Live HTTP integration tests executed against the deployed Docker backend service."""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

import httpx
import pytest

from app.db.seed import DEMO_CONVERSATION_TITLE, DEMO_EMAIL, DEMO_PASSWORD

DEPLOYED_URL = os.environ.get("DEPLOYED_BACKEND_URL", "http://localhost:8000").rstrip("/")


def _parse_sse_body(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[7:].strip()
            elif line.startswith("data: "):
                data_lines.append(line[6:])
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


async def _require_deployed_backend() -> dict[str, Any]:
    """Verify deployed Docker backend is reachable; skip cleanly if not running."""
    try:
        async with httpx.AsyncClient(base_url=DEPLOYED_URL, timeout=5.0) as client:
            live = await client.get("/health/live")
            if live.status_code != 200:
                pytest.skip(f"Deployed backend at {DEPLOYED_URL} returned HTTP {live.status_code}")
            ready = await client.get("/health/ready")
            return dict(ready.json())
    except httpx.HTTPError as exc:
        pytest.skip(f"Deployed backend not reachable at {DEPLOYED_URL}: {exc}")
    return {}


class TestDeployedDockerBackendAPI:
    """Real TCP/HTTP integration tests against containerized Uvicorn + PG + Redis."""

    async def test_deployed_health_and_cors_live_http(self) -> None:
        """Verifies live Docker ``/health/live``, ``/health/ready``, CORS, and ``X-Request-ID``."""
        ready_body = await _require_deployed_backend()
        assert ready_body["status"] == "ready"
        assert ready_body["postgres"] is True
        assert ready_body["redis"] == "ok"
        assert ready_body["llm"] in {"ok", "mock", "unreachable"}

        async with httpx.AsyncClient(base_url=DEPLOYED_URL, timeout=10.0) as client:
            live = await client.get(
                "/health/live",
                headers={"X-Request-ID": "docker-live-check", "Origin": "http://localhost:5173"},
            )
            assert live.status_code == 200
            assert live.json() == {"status": "ok"}
            assert live.headers["x-request-id"] == "docker-live-check"
            assert live.headers["access-control-allow-origin"] == "http://localhost:5173"

            preflight = await client.options(
                "/api/v1/conversations",
                headers={
                    "Origin": "http://localhost:5173",
                    "Access-Control-Request-Method": "GET",
                    "Access-Control-Request-Headers": "Authorization",
                },
            )
            assert preflight.status_code == 200
            assert preflight.headers["access-control-allow-origin"] == "http://localhost:5173"

    async def test_deployed_seeded_demo_user_and_rich_conversation(self) -> None:
        """Verifies Alembic + ``seed.py`` demo user, rich blocks, and export on live Docker."""
        await _require_deployed_backend()
        async with httpx.AsyncClient(base_url=DEPLOYED_URL, timeout=15.0) as client:
            login = await client.post(
                "/api/v1/auth/login",
                json={"email": DEMO_EMAIL, "password": DEMO_PASSWORD},
            )
            assert login.status_code == 200
            assert "x-ratelimit-limit" in login.headers
            headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

            convs = await client.get("/api/v1/conversations", headers=headers)
            assert convs.status_code == 200
            demo_items = [
                item for item in convs.json()["items"] if item["title"] == DEMO_CONVERSATION_TITLE
            ]
            assert len(demo_items) == 1
            demo_conv_id = demo_items[0]["id"]

            msgs = await client.get(
                f"/api/v1/conversations/{demo_conv_id}/messages",
                headers=headers,
            )
            assert msgs.status_code == 200
            items = msgs.json()["items"]
            assert len(items) == 2
            assert [b["type"] for b in items[1]["rich_blocks"]] == ["chart", "image", "choices"]

            exp_md = await client.get(
                f"/api/v1/conversations/{demo_conv_id}/export",
                headers=headers,
                params={"format": "md"},
            )
            assert exp_md.status_code == 200
            assert "Benchmark: Throughput & P95 Latency" in exp_md.text

            logout = await client.post("/api/v1/auth/logout", headers=headers)
            assert logout.status_code == 200

    async def test_deployed_full_user_lifecycle_auth_crud_chat_and_logout(self) -> None:
        """Exercises real Docker register, settings, CRUD, SSE chat, and logout revocation."""
        ready_body = await _require_deployed_backend()
        unique_email = f"docker-e2e-{uuid.uuid4().hex[:10]}@example.com"

        async with httpx.AsyncClient(base_url=DEPLOYED_URL, timeout=60.0) as client:
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": unique_email,
                    "username": "DockerE2E",
                    "password": "StrongPassword123!",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

            me = await client.get("/api/v1/auth/me", headers=headers)
            assert me.status_code == 200
            assert me.json()["email"] == unique_email

            models = await client.get("/api/v1/models", headers=headers)
            assert models.status_code == 200
            assert models.json()["provider"] in {"ollama", "mock"}

            conv = await client.post("/api/v1/conversations", headers=headers, json={})
            assert conv.status_code == 201
            conv_id = conv.json()["id"]

            async with client.stream(
                "POST",
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "Say hello in two words."},
            ) as sse_resp:
                assert sse_resp.status_code == 200
                assert sse_resp.headers["x-accel-buffering"] == "no"
                assert "x-ratelimit-limit" in sse_resp.headers
                events = _parse_sse_body((await sse_resp.aread()).decode("utf-8"))

            event_names = [name for name, _ in events]
            assert event_names[0] == "meta"
            if ready_body["llm"] in {"ok", "mock"}:
                assert "token" in event_names
                assert event_names[-1] == "done"
            else:
                # Host Ollama bound on 127.0.0.1 is unreachable from bridge container
                assert event_names[-1] == "error"

            deleted = await client.delete(f"/api/v1/conversations/{conv_id}", headers=headers)
            assert deleted.status_code == 204

            logout = await client.post("/api/v1/auth/logout", headers=headers)
            assert logout.status_code == 200

            revoked = await client.get("/api/v1/auth/me", headers=headers)
            assert revoked.status_code == 401
            assert revoked.json()["code"] == "UNAUTHORIZED"

    async def test_deployed_immediate_create_then_stream_no_commit_race(self) -> None:
        """Fresh TCP requests immediately chaining POST /conversations -> stream must not 404."""
        ready_body = await _require_deployed_backend()
        unique_email = f"docker-race-{uuid.uuid4().hex[:10]}@example.com"

        async with httpx.AsyncClient(base_url=DEPLOYED_URL, timeout=15.0) as client:
            reg = await client.post(
                "/api/v1/auth/register",
                json={
                    "email": unique_email,
                    "username": "RaceCheck",
                    "password": "StrongPassword123!",
                },
            )
            assert reg.status_code == 201
            headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # Open brand-new TCP clients back-to-back (matching FastAPI post-yield race trigger).
        async with httpx.AsyncClient(base_url=DEPLOYED_URL, timeout=15.0) as c1:
            conv = await c1.post(
                "/api/v1/conversations",
                headers=headers,
                json={"title": "Immediate Stream Race Test"},
            )
            assert conv.status_code == 201
            conv_id = conv.json()["id"]

        async with httpx.AsyncClient(base_url=DEPLOYED_URL, timeout=30.0) as c2:
            async with c2.stream(
                "POST",
                f"/api/v1/conversations/{conv_id}/messages/stream",
                headers=headers,
                json={"content": "Reply with one word: ok"},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                events = _parse_sse_body((await stream_resp.aread()).decode("utf-8"))
                assert events[0][0] == "meta"
                if ready_body["llm"] in {"ok", "mock"}:
                    assert events[-1][0] == "done"
