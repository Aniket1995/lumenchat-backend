"""Canonical ``RichBlock`` Pydantic v2 schemas and safe image URL validation.

Defines the strict 3-variant discriminated union persisted in
``messages.rich_blocks`` and consumed by tools, SSE streaming, sync chat
responses, and the React/MUI frontend (``ChartBlock``, ``ImageBlock``, and
``ChoicesBlock``).
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator

_SAFE_DATA_IMAGE_RE = re.compile(
    r"^data:image/(?:png|jpeg|webp);base64,[A-Za-z0-9+/=]+$",
    re.IGNORECASE,
)


def is_safe_image_url(url: str) -> bool:
    """Return ``True`` only for allowlisted image URLs and raster data URIs.

    WHY: Restricting Markdown and ``ImagePayload`` URLs to ``https://``,
    local ``/assets/`` paths, and raster ``data:image/(png|jpeg|webp);base64``
    URIs prevents ``javascript:``, ``data:text/html``, ``data:image/svg+xml``,
    and plaintext ``http://`` injection vectors.
    """
    if not isinstance(url, str):
        return False
    candidate = url.strip()
    if not candidate or any(ch.isspace() or ord(ch) < 32 for ch in candidate):
        return False

    if candidate.startswith("/assets/"):
        # WHY: Reject protocol-relative paths ("//...") and path traversal ("..")
        # while allowing normal static asset paths such as "/assets/diagram.png".
        return (
            not candidate.startswith("//")
            and len(candidate) > len("/assets/")
            and ".." not in candidate.split("/")
        )

    if candidate.lower().startswith("data:"):
        return bool(_SAFE_DATA_IMAGE_RE.match(candidate))

    parsed = urlsplit(candidate)
    return parsed.scheme.lower() == "https" and bool(parsed.netloc)


class ChartSeries(BaseModel):
    """Single data series definition rendered by Recharts."""

    key: str = Field(min_length=1)
    label: str = Field(min_length=1)
    color: str = Field(default="#1976d2", min_length=1)


class ChartPayload(BaseModel):
    """Canonical payload for ``ChartBlock`` and fenced ```` ```chart ```` blocks."""

    chart_type: Literal["bar", "line", "area", "pie"]
    title: str = Field(min_length=1)
    x_key: str = Field(min_length=1)
    series: list[ChartSeries] = Field(min_length=1)
    data: list[dict[str, Any]] = Field(min_length=1)


class ChartBlock(BaseModel):
    """Rich block representing an interactive chart."""

    type: Literal["chart"] = "chart"
    payload: ChartPayload


class ImagePayload(BaseModel):
    """Canonical payload for ``ImageBlock`` containing inline SVG or safe URL."""

    svg: str | None = None
    url: str | None = None
    alt: str = Field(min_length=1)
    caption: str | None = None

    @field_validator("alt")
    @classmethod
    def _validate_alt_non_empty(cls, value: str) -> str:
        """Ensure ``alt`` contains visible descriptive text."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("ImagePayload 'alt' must not be empty")
        return stripped

    @model_validator(mode="after")
    def _validate_svg_or_safe_url(self) -> ImagePayload:
        """Require at least one non-empty ``svg`` or safe ``url``.

        WHY: Both inline SVG diagrams (``render_diagram``) and external/asset
        images share ``ImageBlock``; enforcing non-emptiness and URL allowlisting
        at the schema boundary guarantees persisted and streamed blocks are safe.
        """
        if self.svg is not None:
            self.svg = self.svg.strip() or None
        if self.url is not None:
            stripped_url = self.url.strip()
            if not stripped_url:
                self.url = None
            elif not is_safe_image_url(stripped_url):
                raise ValueError(
                    "ImagePayload 'url' must use https://, /assets/..., or "
                    "data:image/(png|jpeg|webp);base64,..."
                )
            else:
                self.url = stripped_url

        if not self.svg and not self.url:
            raise ValueError("ImagePayload requires at least one non-empty 'svg' or 'url'")
        return self


class ImageBlock(BaseModel):
    """Rich block representing an inline SVG diagram or validated image."""

    type: Literal["image"] = "image"
    payload: ImagePayload


class ChoiceItem(BaseModel):
    """Single clickable follow-up chip presented after an assistant message."""

    id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    prompt: str = Field(min_length=1)


class ChoicesPayload(BaseModel):
    """Payload wrapper holding follow-up choice chips."""

    items: list[ChoiceItem] = Field(min_length=1)


class ChoicesBlock(BaseModel):
    """Rich block representing interactive follow-up choice chips."""

    type: Literal["choices"] = "choices"
    payload: ChoicesPayload


RichBlock = Annotated[
    ChartBlock | ImageBlock | ChoicesBlock,
    Field(discriminator="type"),
]
