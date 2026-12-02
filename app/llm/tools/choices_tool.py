"""``present_choices`` tool schema and canonical ``ChoicesBlock`` builder."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.schemas.rich_block import ChoiceItem, ChoicesBlock, ChoicesPayload


class PresentChoicesArgs(BaseModel):
    """Flat Pydantic v2 arguments schema for the ``present_choices`` tool."""

    items: list[ChoiceItem] = Field(
        min_length=1,
        max_length=5,
        description="Between 1 and 5 clickable follow-up suggestion items.",
    )


PRESENT_CHOICES_TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "present_choices",
        "description": (
            "Present 1 to 5 clickable follow-up prompt chips at the end of a response."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string"},
                            "label": {"type": "string"},
                            "prompt": {"type": "string"},
                        },
                        "required": ["id", "label", "prompt"],
                    },
                    "description": "Follow-up choice chips shown below the message.",
                },
            },
            "required": ["items"],
        },
    },
}


def present_choices(args: PresentChoicesArgs) -> ChoicesBlock:
    """Validate and convert ``PresentChoicesArgs`` into a ``ChoicesBlock``."""
    return ChoicesBlock(payload=ChoicesPayload(items=args.items))
