"""Model discovery HTTP endpoint (``/api/v1/models``)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from app.core.config import Settings, get_settings
from app.core.dependencies import get_current_user, get_llm_provider
from app.llm.base import BaseLLMProvider
from app.models.user import User
from app.schemas.model import ModelInfo, ModelsListResponse

router = APIRouter(prefix="/models", tags=["models"])


@router.get(
    "",
    response_model=ModelsListResponse,
    status_code=status.HTTP_200_OK,
)
async def list_available_models(
    current_user: User = Depends(get_current_user),
    llm_provider: BaseLLMProvider = Depends(get_llm_provider),
    settings: Settings = Depends(get_settings),
) -> ModelsListResponse:
    """Return active LLM provider metadata and discovered/available models."""
    del current_user  # Dependency enforces authenticated Bearer JWT access.
    discovered = await llm_provider.list_models()
    return ModelsListResponse(
        provider=llm_provider.provider_name,
        default_model=settings.OLLAMA_DEFAULT_MODEL,
        models=[
            ModelInfo(
                name=item.name,
                size_bytes=item.size_bytes,
                available=item.available,
            )
            for item in discovered
        ],
    )
