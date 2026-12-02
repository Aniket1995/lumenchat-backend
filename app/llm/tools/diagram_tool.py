"""``render_diagram`` tool generating XSS-safe deterministic inline SVG diagrams."""

from __future__ import annotations

import html
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.rich_block import ImageBlock, ImagePayload

_NODE_PALETTE: tuple[str, ...] = (
    "#1565c0",
    "#2e7d32",
    "#6a1b9a",
    "#00695c",
    "#ef6c00",
    "#37474f",
)
_MAX_NODE_TEXT_LEN = 22


class RenderDiagramArgs(BaseModel):
    """Flat Pydantic v2 arguments schema for the ``render_diagram`` tool."""

    title: str = Field(min_length=1, max_length=120)
    subtitle: str | None = Field(default=None, max_length=160)
    nodes: list[str] = Field(min_length=1, max_length=12)
    layout: Literal["horizontal", "vertical"] = "horizontal"

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        """Strip whitespace and enforce a non-empty diagram title."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Diagram title must not be empty")
        return stripped

    @field_validator("subtitle")
    @classmethod
    def _normalize_subtitle(cls, value: str | None) -> str | None:
        """Normalize optional subtitle strings."""
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("nodes")
    @classmethod
    def _validate_nodes(cls, values: list[str]) -> list[str]:
        """Strip node labels and ensure every node is non-empty."""
        cleaned = [item.strip() for item in values if item and item.strip()]
        if not cleaned:
            raise ValueError("Diagram must include at least one non-empty node")
        return cleaned


RENDER_DIAGRAM_TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "render_diagram",
        "description": (
            "Generate a clean sequential architecture or flow diagram as an inline SVG image."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Diagram heading.",
                },
                "subtitle": {
                    "type": "string",
                    "description": "Optional subtitle or caption.",
                },
                "nodes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Ordered step or component labels (1 to 12 items).",
                },
                "layout": {
                    "type": "string",
                    "enum": ["horizontal", "vertical"],
                    "description": "Flow direction (horizontal or vertical).",
                },
            },
            "required": ["title", "nodes"],
        },
    },
}


def _truncate_label(text: str, max_len: int = _MAX_NODE_TEXT_LEN) -> str:
    """Truncate raw text before ``html.escape`` so XML entities are never split."""
    if len(text) <= max_len:
        return text
    return f"{text[: max_len - 3].rstrip()}..."


def _build_horizontal_svg(args: RenderDiagramArgs) -> str:
    """Render a deterministic left-to-right SVG flow using allowlisted primitives."""
    box_w, box_h = 136, 56
    gap = 34
    pad_x = 24
    header_h = 64 if args.subtitle else 46
    count = len(args.nodes)
    width = pad_x * 2 + count * box_w + max(0, count - 1) * gap
    height = header_h + box_h + 28

    safe_title = html.escape(args.title, quote=True)
    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{safe_title}">',
        f'<rect width="{width}" height="{height}" rx="12" fill="#0f172a"/>',
        f'<text x="{width // 2}" y="26" fill="#f8fafc" font-family="sans-serif" '
        f'font-size="14" font-weight="700" text-anchor="middle">{safe_title}</text>',
    ]
    if args.subtitle:
        safe_subtitle = html.escape(args.subtitle, quote=True)
        elements.append(
            f'<text x="{width // 2}" y="44" fill="#94a3b8" font-family="sans-serif" '
            f'font-size="11" text-anchor="middle">{safe_subtitle}</text>'
        )

    box_y = header_h
    mid_y = box_y + box_h // 2
    for idx, node in enumerate(args.nodes):
        box_x = pad_x + idx * (box_w + gap)
        fill = _NODE_PALETTE[idx % len(_NODE_PALETTE)]
        safe_node = html.escape(_truncate_label(node), quote=True)
        elements.append(
            f'<rect x="{box_x}" y="{box_y}" width="{box_w}" height="{box_h}" '
            f'rx="8" fill="{fill}" stroke="#cbd5e1" stroke-width="1"/>'
        )
        elements.append(
            f'<text x="{box_x + box_w // 2}" y="{mid_y + 4}" fill="#ffffff" '
            f'font-family="sans-serif" font-size="11" font-weight="600" '
            f'text-anchor="middle">{safe_node}</text>'
        )
        if idx < count - 1:
            x1 = box_x + box_w
            x2 = x1 + gap - 6
            elements.append(
                f'<line x1="{x1}" y1="{mid_y}" x2="{x2}" y2="{mid_y}" '
                f'stroke="#94a3b8" stroke-width="2"/>'
            )
            elements.append(
                f'<polygon points="{x2},{mid_y - 4} {x1 + gap},{mid_y} {x2},{mid_y + 4}" '
                f'fill="#94a3b8"/>'
            )

    elements.append("</svg>")
    return "".join(elements)


def _build_vertical_svg(args: RenderDiagramArgs) -> str:
    """Render a deterministic top-to-bottom SVG flow using allowlisted primitives."""
    box_w, box_h = 220, 44
    gap = 26
    width = 320
    header_h = 64 if args.subtitle else 46
    count = len(args.nodes)
    height = header_h + count * box_h + max(0, count - 1) * gap + 24

    safe_title = html.escape(args.title, quote=True)
    cx = width // 2
    box_x = (width - box_w) // 2
    elements: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{safe_title}">',
        f'<rect width="{width}" height="{height}" rx="12" fill="#0f172a"/>',
        f'<text x="{cx}" y="26" fill="#f8fafc" font-family="sans-serif" '
        f'font-size="14" font-weight="700" text-anchor="middle">{safe_title}</text>',
    ]
    if args.subtitle:
        safe_subtitle = html.escape(args.subtitle, quote=True)
        elements.append(
            f'<text x="{cx}" y="44" fill="#94a3b8" font-family="sans-serif" '
            f'font-size="11" text-anchor="middle">{safe_subtitle}</text>'
        )

    for idx, node in enumerate(args.nodes):
        box_y = header_h + idx * (box_h + gap)
        fill = _NODE_PALETTE[idx % len(_NODE_PALETTE)]
        safe_node = html.escape(_truncate_label(node, max_len=28), quote=True)
        elements.append(
            f'<rect x="{box_x}" y="{box_y}" width="{box_w}" height="{box_h}" '
            f'rx="8" fill="{fill}" stroke="#cbd5e1" stroke-width="1"/>'
        )
        elements.append(
            f'<text x="{cx}" y="{box_y + box_h // 2 + 4}" fill="#ffffff" '
            f'font-family="sans-serif" font-size="11" font-weight="600" '
            f'text-anchor="middle">{safe_node}</text>'
        )
        if idx < count - 1:
            y1 = box_y + box_h
            y2 = y1 + gap - 6
            elements.append(
                f'<line x1="{cx}" y1="{y1}" x2="{cx}" y2="{y2}" '
                f'stroke="#94a3b8" stroke-width="2"/>'
            )
            elements.append(
                f'<polygon points="{cx - 4},{y2} {cx},{y1 + gap} {cx + 4},{y2}" '
                f'fill="#94a3b8"/>'
            )

    elements.append("</svg>")
    return "".join(elements)


def render_diagram(args: RenderDiagramArgs) -> ImageBlock:
    """Render ``RenderDiagramArgs`` into a sanitized inline SVG ``ImageBlock``.

    WHY: Constructing SVGs deterministically on the backend with ``html.escape``
    and strictly allowlisted geometric elements (``svg``, ``rect``, ``line``,
    ``polygon``, ``text``) eliminates arbitrary SVG script injection from LLMs.
    """
    svg_markup = (
        _build_vertical_svg(args)
        if args.layout == "vertical"
        else _build_horizontal_svg(args)
    )
    alt_text = f"{args.title}: {' -> '.join(args.nodes)}"
    caption_text = args.subtitle or args.title
    return ImageBlock(
        payload=ImagePayload(
            svg=svg_markup,
            alt=alt_text,
            caption=caption_text,
        )
    )
