"""Canonical LLM rich-content tools and registry exports."""

from app.llm.tools.chart_tool import RenderChartArgs, render_chart
from app.llm.tools.choices_tool import PresentChoicesArgs, present_choices
from app.llm.tools.diagram_tool import RenderDiagramArgs, render_diagram
from app.llm.tools.registry import (
    ToolExecutionResult,
    execute_tool,
    get_tool_definitions,
)

__all__ = [
    "PresentChoicesArgs",
    "RenderChartArgs",
    "RenderDiagramArgs",
    "ToolExecutionResult",
    "execute_tool",
    "get_tool_definitions",
    "present_choices",
    "render_chart",
    "render_diagram",
]
