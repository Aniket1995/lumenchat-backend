"""ORM model registry exporting Base and all mapped database entities."""

from app.db.base import Base
from app.models.attachment import Attachment
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.user import User, UserSettings

__all__ = [
    "Attachment",
    "Base",
    "Conversation",
    "Message",
    "User",
    "UserSettings",
]
