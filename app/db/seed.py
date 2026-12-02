"""Idempotent database seed script for local development and demo data.

Runnable directly via ``python -m app.db.seed`` without duplicating users,
settings, or the rich sample conversation on repeated executions.
"""

from __future__ import annotations

import asyncio
import html
import logging
from typing import Any

from pwdlib import PasswordHash
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.session import dispose_engine, get_session_factory
from app.models import Conversation, Message, User, UserSettings

logger = logging.getLogger(__name__)

DEMO_EMAIL = "demo@example.com"
DEMO_PASSWORD = "DemoPass123!"
DEMO_USERNAME = "Demo User"
DEMO_CONVERSATION_TITLE = "Platform Architecture & Rich Content Demo"

_PASSWORD_HASHER = PasswordHash.recommended()


def _build_demo_architecture_svg() -> str:
    """Build a deterministic, XML-escaped inline SVG diagram for the seed message."""
    boxes = [
        (24, 70, 128, 70, "#1565c0", "React + MUI", "SSE & REST"),
        (184, 70, 132, 70, "#2e7d32", "FastAPI API", "Auth & RateLimit"),
        (348, 70, 132, 70, "#6a1b9a", "Service Layer", "Chat & Tools"),
        (512, 22, 112, 52, "#00695c", "PostgreSQL 16", "Asyncpg + JSONB"),
        (512, 86, 112, 52, "#ef6c00", "Redis 7", "Cache & Blocklist"),
        (512, 150, 112, 52, "#37474f", "Ollama LLM", "gemma4:e2b"),
    ]
    elements: list[str] = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 648 224" '
        'width="648" height="224" role="img" '
        f'aria-label="{html.escape("Platform Architecture Diagram")}">',
        '<rect width="648" height="224" rx="12" fill="#0f172a"/>',
        '<line x1="152" y1="105" x2="184" y2="105" stroke="#94a3b8" stroke-width="2"/>',
        '<line x1="316" y1="105" x2="348" y2="105" stroke="#94a3b8" stroke-width="2"/>',
        '<line x1="480" y1="105" x2="512" y2="48" stroke="#94a3b8" stroke-width="2"/>',
        '<line x1="480" y1="105" x2="512" y2="112" stroke="#94a3b8" stroke-width="2"/>',
        '<line x1="480" y1="105" x2="512" y2="176" stroke="#94a3b8" stroke-width="2"/>',
    ]
    for x, y, width, height, fill, title, subtitle in boxes:
        safe_title = html.escape(title)
        safe_subtitle = html.escape(subtitle)
        cx = x + width // 2
        elements.append(
            f'<rect x="{x}" y="{y}" width="{width}" height="{height}" '
            f'rx="8" fill="{fill}" stroke="#cbd5e1" stroke-width="1"/>'
        )
        elements.append(
            f'<text x="{cx}" y="{y + 26}" fill="#ffffff" font-family="sans-serif" '
            f'font-size="12" font-weight="700" text-anchor="middle">{safe_title}</text>'
        )
        elements.append(
            f'<text x="{cx}" y="{y + 44}" fill="#e2e8f0" font-family="sans-serif" '
            f'font-size="10" text-anchor="middle">{safe_subtitle}</text>'
        )
    elements.append("</svg>")
    return "".join(elements)


def _build_demo_messages(conversation_id: Any, default_model: str) -> list[Message]:
    """Construct rich user and assistant messages for the demo conversation."""
    user_prompt = (
        "Summarize the platform architecture, show a latency & throughput comparison "
        "table, checklist, Python async snippet, chart, diagram, and follow-up choices."
    )

    assistant_markdown = (
        "Here is an overview of the **ChatGPT Clone MVP** architecture:\n\n"
        "### Component Summary\n\n"
        "| Layer | Technology | Responsibility |\n"
        "| :--- | :--- | :--- |\n"
        "| API | FastAPI + Pydantic v2 | HTTP validation, SSE streaming, rate limits |\n"
        "| Persistence | PostgreSQL 16 + SQLAlchemy 2.0 | "
        "Users, conversations, sequenced messages |\n"
        "| Cache | Redis 7 + `TTLCache` | Fail-open cache-aside & JWT `jti` revocation |\n"
        f"| Inference | Ollama (`{default_model}`) | Local streaming chat & rich tools |\n\n"
        "### Key Engineering Guarantees\n\n"
        "- Strict 4-layer separation (`endpoints` -> `services` -> `repositories` -> `models`)\n"
        "- Monotonic message ordering via PostgreSQL `BIGINT Identity()` (`sequence`)\n"
        "- [x] Non-blocking SSE streaming with client-abort (`is_stopped=true`)\n"
        "- [x] Deterministic `RichBlock` validation and safe SVG sanitization\n\n"
        "### Async Session Pattern\n\n"
        "```python\n"
        "async def get_conversation(session: AsyncSession, conv_id: UUID) -> Conversation | None:\n"
        "    stmt = select(Conversation).where(Conversation.id == conv_id)\n"
        "    return await session.scalar(stmt)\n"
        "```\n"
    )

    rich_blocks: list[dict[str, Any]] = [
        {
            "type": "chart",
            "payload": {
                "chart_type": "bar",
                "title": "Benchmark: Throughput & P95 Latency",
                "x_key": "stage",
                "series": [
                    {"key": "tokens_per_sec", "label": "Tokens / sec", "color": "#1976d2"},
                    {"key": "p95_ms", "label": "P95 Latency (ms)", "color": "#2e7d32"},
                ],
                "data": [
                    {"stage": "Warmup", "tokens_per_sec": 92, "p95_ms": 190},
                    {"stage": "Steady", "tokens_per_sec": 110, "p95_ms": 145},
                    {"stage": "Cached", "tokens_per_sec": 114, "p95_ms": 118},
                ],
            },
        },
        {
            "type": "image",
            "payload": {
                "svg": _build_demo_architecture_svg(),
                "alt": (
                    "4-layer backend architecture diagram connecting React, FastAPI, "
                    "Postgres, Redis, and Ollama"
                ),
                "caption": "System Architecture Overview",
            },
        },
        {
            "type": "choices",
            "payload": {
                "items": [
                    {
                        "id": "c1",
                        "label": "Explain sequence ordering",
                        "prompt": (
                            "Why does messages.sequence use BIGINT Identity() "
                            "instead of created_at?"
                        ),
                    },
                    {
                        "id": "c2",
                        "label": "Compare Redis vs TTLCache",
                        "prompt": (
                            "Show how the Redis and in-memory TTLCache "
                            "fail-open fallback behaves."
                        ),
                    },
                    {
                        "id": "c3",
                        "label": "Show SSE event protocol",
                        "prompt": "List all typed SSE events emitted during streaming chat.",
                    },
                ]
            },
        },
    ]

    return [
        Message(
            conversation_id=conversation_id,
            role="user",
            content=user_prompt,
        ),
        Message(
            conversation_id=conversation_id,
            role="assistant",
            content=assistant_markdown,
            rich_blocks=rich_blocks,
            token_usage={
                "prompt_tokens": 38,
                "eval_tokens": 164,
                "ttft_ms": 142,
                "tokens_per_sec": 108.5,
                "cache_status": "miss",
            },
        ),
    ]


async def seed_database(session: AsyncSession) -> dict[str, Any]:
    """Idempotently seed the demo user, default settings, and rich sample conversation.

    Parameters
    ----------
    session:
        Active ``AsyncSession`` used to query and insert missing demo records.

    Returns
    -------
    dict[str, Any]
        Summary of created vs existing records for observability and testing.
    """
    settings = get_settings()
    default_model = settings.OLLAMA_DEFAULT_MODEL

    user = await session.scalar(select(User).where(User.email == DEMO_EMAIL))
    user_created = False
    if user is None:
        user = User(
            email=DEMO_EMAIL,
            username=DEMO_USERNAME,
            hashed_password=_PASSWORD_HASHER.hash(DEMO_PASSWORD),
            is_active=True,
        )
        session.add(user)
        await session.flush()
        user_created = True

    user_settings = await session.scalar(
        select(UserSettings).where(UserSettings.user_id == user.id)
    )
    settings_created = False
    if user_settings is None:
        user_settings = UserSettings(
            user_id=user.id,
            theme_mode="dark",
            default_model=default_model,
            temperature=0.7,
            stream_responses=True,
            enable_thinking=False,
        )
        session.add(user_settings)
        await session.flush()
        settings_created = True

    conversation = await session.scalar(
        select(Conversation).where(
            Conversation.user_id == user.id,
            Conversation.title == DEMO_CONVERSATION_TITLE,
        )
    )
    conversation_created = False
    messages_created = 0
    if conversation is None:
        conversation = Conversation(
            user_id=user.id,
            title=DEMO_CONVERSATION_TITLE,
            model=default_model,
            is_pinned=True,
        )
        session.add(conversation)
        await session.flush()
        conversation_created = True

        # WHY: Adding messages individually in order guarantees sequential
        # Identity() sequence assignment across databases and drivers.
        for msg in _build_demo_messages(conversation.id, default_model):
            session.add(msg)
            await session.flush()
            messages_created += 1

    return {
        "user_created": user_created,
        "settings_created": settings_created,
        "conversation_created": conversation_created,
        "messages_created": messages_created,
    }


async def run_seed() -> dict[str, Any]:
    """Execute ``seed_database`` inside a managed transaction and dispose the engine."""
    session_factory = get_session_factory()
    try:
        async with session_factory() as session:
            async with session.begin():
                result = await seed_database(session)
        return result
    finally:
        await dispose_engine()


def main() -> None:
    """CLI entrypoint for ``python -m app.db.seed``."""
    logging.basicConfig(level=logging.INFO)
    result = asyncio.run(run_seed())
    logger.info("Database seed completed: %s", result)


if __name__ == "__main__":
    main()
