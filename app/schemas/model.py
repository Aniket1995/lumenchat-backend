"""Pydantic v2 response schemas for ``GET /api/v1/models``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ModelInfo(BaseModel):
    """Public metadata describing one discovered or fallback LLM model."""

    name: str
    size_bytes: int | None = None
    available: bool = True


class ModelsListResponse(BaseModel):
    """Response payload for ``GET /api/v1/models``."""

    provider: Literal["ollama", "mock"]
    default_model: str
    models: list[ModelInfo]
