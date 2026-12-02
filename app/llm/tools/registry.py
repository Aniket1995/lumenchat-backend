"""Tool registry exposing schema definitions and safe execution dispatch."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from app.llm.tool_parser import (
    ToolArgumentParseError,
    normalize_chart_arguments,
    repair_tool_arguments,
)
from app.llm.tools.chart_tool import (
    RENDER_CHART_TOOL_DEFINITION,
    RenderChartArgs,
    render_chart,
)
from app.llm.tools.choices_tool import (
    PRESENT_CHOICES_TOOL_DEFINITION,
    PresentChoicesArgs,
    present_choices,
)
from app.llm.tools.diagram_tool import (
    RENDER_DIAGRAM_TOOL_DEFINITION,
    RenderDiagramArgs,
    render_diagram,
)
from app.schemas.rich_block import RichBlock

logger = logging.getLogger(__name__)


class ToolExecutionResult(BaseModel):
    """Normalized outcome of executing a single LLM tool call."""

    tool_name: str
    success: bool
    result: dict[str, Any]
    rich_block: RichBlock | None = None


@dataclass(frozen=True, slots=True)
class _ToolSpec:
    """Internal descriptor binding a tool definition, Pydantic args, and handler."""

    definition: dict[str, Any]
    args_model: type[BaseModel]
    handler: Callable[[Any], RichBlock]
    summary_builder: Callable[[RichBlock], dict[str, Any]]


def _summarize_rich_block(block: RichBlock) -> dict[str, Any]:
    """Build a compact JSON-serializable summary for ``tool_result`` replay.

    WHY: Replaying an entire inline SVG or large dataset back into the LLM
    context wastes scarce tokens on RTX 2060's ``num_ctx=4096`` budget.
    """
    if block.type == "chart":
        return {
            "status": "ok",
            "block_type": "chart",
            "chart_type": block.payload.chart_type,
            "title": block.payload.title,
            "points": len(block.payload.data),
        }
    if block.type == "image":
        return {
            "status": "ok",
            "block_type": "image",
            "alt": block.payload.alt,
            "has_svg": bool(block.payload.svg),
        }
    return {
        "status": "ok",
        "block_type": "choices",
        "count": len(block.payload.items),
    }


_TOOL_REGISTRY: dict[str, _ToolSpec] = {
    "render_chart": _ToolSpec(
        definition=RENDER_CHART_TOOL_DEFINITION,
        args_model=RenderChartArgs,
        handler=render_chart,
        summary_builder=_summarize_rich_block,
    ),
    "render_diagram": _ToolSpec(
        definition=RENDER_DIAGRAM_TOOL_DEFINITION,
        args_model=RenderDiagramArgs,
        handler=render_diagram,
        summary_builder=_summarize_rich_block,
    ),
    "present_choices": _ToolSpec(
        definition=PRESENT_CHOICES_TOOL_DEFINITION,
        args_model=PresentChoicesArgs,
        handler=present_choices,
        summary_builder=_summarize_rich_block,
    ),
}


def get_tool_definitions() -> list[dict[str, Any]]:
    """Return Ollama/OpenAI-compatible JSON-schema definitions for all tools."""
    return [dict(spec.definition) for spec in _TOOL_REGISTRY.values()]


def execute_tool(name: str, raw_arguments: dict[str, Any] | str) -> ToolExecutionResult:
    """Repair arguments, validate with Pydantic v2, and run the named tool.

    WHY: Invalid tool names or malformed LLM arguments return a structured
    ``ToolExecutionResult(success=False, ...)`` rather than raising, allowing
    the chat orchestrator to emit ``tool_result`` errors and recover cleanly.
    """
    spec = _TOOL_REGISTRY.get(name)
    if spec is None:
        logger.warning("Rejected unknown tool call name=%s", name)
        return ToolExecutionResult(
            tool_name=name,
            success=False,
            result={"status": "error", "error": f"Unknown tool: {name}"},
            rich_block=None,
        )

    try:
        repaired_args = repair_tool_arguments(raw_arguments)
    except ToolArgumentParseError as exc:
        logger.warning("Tool argument parse failure name=%s error=%s", name, exc)
        return ToolExecutionResult(
            tool_name=name,
            success=False,
            result={"status": "error", "error": str(exc)},
            rich_block=None,
        )

    if name == "render_chart":
        repaired_args = normalize_chart_arguments(repaired_args)

    try:
        validated_args = spec.args_model.model_validate(repaired_args)
    except ValidationError as exc:
        # WHY: Pydantic v2 ``errors()`` can include raw Exception objects in ``ctx``;
        # round-tripping ``exc.json()`` guarantees a clean JSON-serializable list.
        details = json.loads(exc.json(include_url=False))
        logger.warning("Tool argument validation failure name=%s errors=%s", name, len(details))
        return ToolExecutionResult(
            tool_name=name,
            success=False,
            result={
                "status": "error",
                "error": f"Invalid arguments for tool '{name}'",
                "details": details,
            },
            rich_block=None,
        )

    block = spec.handler(validated_args)
    return ToolExecutionResult(
        tool_name=name,
        success=True,
        result=spec.summary_builder(block),
        rich_block=block,
    )
