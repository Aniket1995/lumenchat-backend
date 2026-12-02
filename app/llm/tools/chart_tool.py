"""``render_chart`` tool schema and canonical ``ChartBlock`` builder."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.rich_block import ChartBlock, ChartPayload, ChartSeries


class RenderChartArgs(BaseModel):
    """Flat Pydantic v2 arguments schema for the ``render_chart`` tool."""

    chart_type: Literal["bar", "line", "area", "pie"] = Field(
        description="Visualization type: bar, line, area, or pie."
    )
    title: str = Field(min_length=1, description="Human-readable chart title.")
    x_key: str = Field(
        min_length=1,
        description="Key name in each data item used for X-axis or pie slice labels.",
    )
    series: list[ChartSeries] = Field(
        min_length=1,
        description="One or more numeric series definitions ({key, label, color}).",
    )
    data: list[dict[str, Any]] = Field(
        min_length=1,
        description="Array of row objects keyed by x_key and each series key.",
    )


RENDER_CHART_TOOL_DEFINITION: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "render_chart",
        "description": (
            "Render an interactive bar, line, area, or pie chart from structured data. "
            "Always invoke this tool when the user asks for charts, plots, graphs, or visual "
            "metric comparisons. Example arguments: "
            '{"chart_type": "bar", "title": "Comparison", "x_key": "metric", '
            '"series": [{"key": "option_a", "label": "Option A"}, '
            '{"key": "option_b", "label": "Option B"}], '
            '"data": [{"metric": "Speed", "option_a": 9, "option_b": 5}]}.'
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "area", "pie"],
                    "description": "Chart visualization type.",
                },
                "title": {
                    "type": "string",
                    "description": "Chart title displayed above the visualization.",
                },
                "x_key": {
                    "type": "string",
                    "description": "Property name in data items for X-axis or slice labels.",
                },
                "series": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "label": {"type": "string"},
                            "color": {"type": "string"},
                        },
                        "required": ["key", "label"],
                    },
                    "description": "Series definitions for plotted values.",
                },
                "data": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Data records containing x_key and series keys.",
                },
            },
            "required": ["chart_type", "title", "x_key", "series", "data"],
        },
    },
}


def render_chart(args: RenderChartArgs) -> ChartBlock:
    """Validate and convert ``RenderChartArgs`` into a canonical ``ChartBlock``."""
    payload = ChartPayload(
        chart_type=args.chart_type,
        title=args.title,
        x_key=args.x_key,
        series=args.series,
        data=args.data,
    )
    return ChartBlock(payload=payload)
