"""Aggregated ``/api/v1`` FastAPI router registering domain endpoint modules."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints.attachments import router as attachments_router
from app.api.v1.endpoints.auth import router as auth_router
from app.api.v1.endpoints.conversations import router as conversations_router
from app.api.v1.endpoints.messages import router as messages_router
from app.api.v1.endpoints.models import router as models_router
from app.api.v1.endpoints.settings import router as settings_router

api_v1_router = APIRouter()
api_v1_router.include_router(auth_router)
api_v1_router.include_router(attachments_router)
api_v1_router.include_router(settings_router)
api_v1_router.include_router(models_router)
api_v1_router.include_router(conversations_router)
api_v1_router.include_router(messages_router)
