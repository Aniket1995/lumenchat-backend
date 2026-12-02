"""Unit tests for canonical RichBlock/SSE schemas, tools, and self-healing parser."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from uuid import uuid4

import pytest
from pydantic import TypeAdapter, ValidationError

from app.core.config import get_settings
from app.llm.mock_provider import (
    _DEFAULT_CHART_PAYLOAD,
    _DEFAULT_CHOICES_ARGS,
    _DEFAULT_DIAGRAM_ARGS,
)
from app.llm.tool_parser import (
    MAX_TOOL_ITERATIONS,
    ToolArgumentParseError,
    build_fallback_choices,
    extract_fenced_charts,
    repair_tool_arguments,
    sanitize_markdown_images,
)
from app.llm.tools import (
    RenderDiagramArgs,
    execute_tool,
    get_tool_definitions,
    render_diagram,
)
from app.schemas.rich_block import (
    ChartBlock,
    ChartPayload,
    ChartSeries,
    ChoiceItem,
    ChoicesBlock,
    ChoicesPayload,
    ImageBlock,
    ImagePayload,
    RichBlock,
    is_safe_image_url,
)
from app.schemas.sse import (
    SSEChoicesData,
    SSEDoneData,
    SSEErrorData,
    SSEMetaData,
    SSERichBlockData,
    SSEThinkingData,
    SSETokenData,
    SSETokenUsage,
    SSEToolCallData,
    SSEToolResultData,
    format_sse_event,
)

_RICH_BLOCK_ADAPTER: TypeAdapter[RichBlock] = TypeAdapter(RichBlock)


class TestRichBlockAndSSESchemas:
    """Validation tests for canonical ``RichBlock`` and SSE payload models."""

    def test_rich_block_discriminated_union_accepts_all_three_variants(self) -> None:
        """Discriminated union parses chart, image, and choices blocks accurately."""
        chart = _RICH_BLOCK_ADAPTER.validate_python(
            {"type": "chart", "payload": _DEFAULT_CHART_PAYLOAD}
        )
        image = _RICH_BLOCK_ADAPTER.validate_python(
            {
                "type": "image",
                "payload": {
                    "url": "/assets/arch.png",
                    "alt": "Architecture diagram",
                    "caption": "System layout",
                },
            }
        )
        choices = _RICH_BLOCK_ADAPTER.validate_python(
            {"type": "choices", "payload": _DEFAULT_CHOICES_ARGS}
        )

        assert isinstance(chart, ChartBlock)
        assert isinstance(image, ImageBlock)
        assert isinstance(choices, ChoicesBlock)

    def test_chart_payload_rejects_empty_series_or_data(self) -> None:
        """ChartPayload requires non-empty series and data arrays."""
        with pytest.raises(ValidationError):
            ChartPayload(
                chart_type="bar",
                title="Empty",
                x_key="month",
                series=[],
                data=[{"month": "Jan", "v": 1}],
            )
        with pytest.raises(ValidationError):
            ChartPayload(
                chart_type="line",
                title="Empty",
                x_key="month",
                series=[ChartSeries(key="v", label="Value")],
                data=[],
            )

    def test_image_payload_requires_svg_or_safe_url(self) -> None:
        """ImagePayload enforces non-empty svg/url and safe URL schemes."""
        with pytest.raises(ValidationError):
            ImagePayload(alt="Missing source")

        with pytest.raises(ValidationError):
            ImagePayload(svg="   ", url="", alt="Blank sources")

        with pytest.raises(ValidationError):
            ImagePayload(svg="<svg/>", alt="   ")

        with pytest.raises(ValidationError):
            ImagePayload(url="javascript:alert(1)", alt="XSS")

        with pytest.raises(ValidationError):
            ImagePayload(url="http://insecure.example.com/a.png", alt="Plain HTTP")

        with pytest.raises(ValidationError):
            ImagePayload(url="data:image/svg+xml;base64,PHN2Zz4=", alt="SVG data URI")

        valid_svg = ImagePayload(svg="<svg></svg>", url="", alt="Diagram")
        assert valid_svg.svg == "<svg></svg>"
        assert valid_svg.url is None

        valid_https = ImagePayload(url="https://cdn.example.com/pic.webp", alt="Chart")
        assert valid_https.url == "https://cdn.example.com/pic.webp"

    def test_is_safe_image_url_allowlist(self) -> None:
        """Allowlist accepts https, /assets/, and raster base64 data URIs only."""
        assert is_safe_image_url("https://example.com/img.png") is True
        assert is_safe_image_url("HTTPS://EXAMPLE.COM/img.png") is True
        assert is_safe_image_url("/assets/diagram.png") is True
        assert is_safe_image_url("data:image/png;base64,iVBORw0KGgo=") is True
        assert is_safe_image_url("DATA:IMAGE/JPEG;base64,/9j/4AAQ") is True
        assert is_safe_image_url("data:image/webp;base64,UklGRg==") is True

        assert is_safe_image_url("javascript:alert(1)") is False
        assert is_safe_image_url("vbscript:msgbox(1)") is False
        assert is_safe_image_url("file:///etc/passwd") is False
        assert is_safe_image_url("http://example.com/img.png") is False
        assert is_safe_image_url("data:text/html;base64,PHNjcmlwdD4=") is False
        assert is_safe_image_url("data:image/svg+xml;base64,PHN2Zz4=") is False
        assert is_safe_image_url("/assets/../secret.png") is False
        assert is_safe_image_url("//evil.example.com/x.png") is False
        assert is_safe_image_url("https://example.com/a b.png") is False

    def test_sse_models_and_format_sse_event(self) -> None:
        """All 9 SSE event schemas validate and serialize cleanly."""
        conv_id = uuid4()
        user_msg_id = uuid4()
        asst_msg_id = uuid4()

        meta = SSEMetaData(
            conversation_id=conv_id,
            conversation_title="Latency Check",
            user_message_id=user_msg_id,
            assistant_message_id=asst_msg_id,
            model="gemma4:e2b",
        )
        frame = format_sse_event("meta", meta)
        assert frame.startswith("event: meta\ndata: ")
        assert frame.endswith("\n\n")
        parsed_meta = json.loads(frame.split("data: ", 1)[1].strip())
        assert parsed_meta["conversation_id"] == str(conv_id)

        assert SSEThinkingData(delta="thought").delta == "thought"
        assert SSETokenData(delta="hello").delta == "hello"
        assert SSEToolCallData(id="c1", name="render_chart", arguments={"a": 1}).name == (
            "render_chart"
        )
        assert SSEToolResultData(id="c1", name="render_chart", result={"ok": True}, latency_ms=5)

        rich_chart = SSERichBlockData(
            type="chart",
            payload=ChartPayload.model_validate(_DEFAULT_CHART_PAYLOAD),
        )
        assert rich_chart.type == "chart"
        rich_img = SSERichBlockData(
            type="image",
            payload={"svg": "<svg/>", "alt": "Diagram"},  # type: ignore[arg-type]
        )
        assert rich_img.type == "image"

        with pytest.raises(ValidationError):
            SSERichBlockData(
                type="chart",
                payload=ImagePayload(svg="<svg/>", alt="Wrong type"),
            )

        with pytest.raises(ValidationError):
            SSERichBlockData(
                type="image",
                payload=ChartPayload.model_validate(_DEFAULT_CHART_PAYLOAD),
            )

        choices = SSEChoicesData(items=[ChoiceItem(id="c1", label="More", prompt="More info")])
        assert len(choices.items) == 1

        done = SSEDoneData(
            message_id=asst_msg_id,
            is_stopped=False,
            usage=SSETokenUsage(
                prompt_tokens=10,
                eval_tokens=20,
                ttft_ms=100,
                tokens_per_sec=95.5,
                cache_status="miss",
            ),
        )
        done_frame = format_sse_event("done", done)
        assert '"cache_status":"miss"' in done_frame or '"cache_status": "miss"' in done_frame

        err_frame = format_sse_event("error", SSEErrorData(code="LLM_ERROR", message="Boom"))
        assert "event: error\n" in err_frame

        dict_frame = format_sse_event("ping", {"ok": True})
        assert dict_frame == 'event: ping\ndata: {"ok": true}\n\n'

        with pytest.raises(ValueError):
            format_sse_event("bad\nevent", {"ok": True})


class TestToolArgumentRepairAndFencedParsers:
    """Tests for ``tool_parser.py`` self-healing, chart extraction, and sanitization."""

    def test_max_tool_iterations_constant_matches_settings(self) -> None:
        """Bounded iteration cap equals 3 and aligns with Settings."""
        assert MAX_TOOL_ITERATIONS == 3
        assert get_settings().MAX_TOOL_ITERATIONS == MAX_TOOL_ITERATIONS

    def test_repair_tool_arguments_handles_varied_malformed_inputs(self) -> None:
        """Repairs dicts, stringified JSON, fenced JSON, trailing commas, and prose."""
        assert repair_tool_arguments({"a": 1}) == {"a": 1}
        assert repair_tool_arguments('{"a": 1, "b": "x"}') == {"a": 1, "b": "x"}

        double_encoded = json.dumps(json.dumps({"title": "Double", "count": 2}))
        assert repair_tool_arguments(double_encoded) == {"title": "Double", "count": 2}

        fenced = '```json\n{\n  "title": "A, B, }", \n  "items": [1, 2,],\n}\n```'
        assert repair_tool_arguments(fenced) == {"title": "A, B, }", "items": [1, 2]}

        single_quoted = "{'title': 'Single Quotes', 'ok': True, 'vals': [1, 2,]}"
        assert repair_tool_arguments(single_quoted) == {
            "title": "Single Quotes",
            "ok": True,
            "vals": [1, 2],
        }

        with_prose = 'Sure! Here are the args: {"x": 42, "nested": {"y": 1},} Hope that helps.'
        assert repair_tool_arguments(with_prose) == {"x": 42, "nested": {"y": 1}}

    @pytest.mark.parametrize(
        "bad_input",
        [
            "",
            "   ",
            "not json at all",
            "[1, 2, 3]",
            '{"unclosed": true',
            12345,
        ],
    )
    def test_repair_tool_arguments_rejects_unrecoverable_inputs(self, bad_input: object) -> None:
        """Unrecoverable inputs raise ``ToolArgumentParseError`` (a ``ValueError``)."""
        with pytest.raises(ToolArgumentParseError):
            repair_tool_arguments(bad_input)  # type: ignore[arg-type]

    def test_extract_fenced_charts_valid_multiple_and_malformed_fallback(self) -> None:
        """Valid fenced chart blocks become ChartBlocks; malformed ones stay safely."""
        second_chart = {
            "chart_type": "line",
            "title": "Error Rate",
            "x_key": "day",
            "series": [{"key": "errors", "label": "Errors"}],
            "data": [{"day": "Mon", "errors": 2}],
        }
        markdown = (
            "Intro paragraph.\n\n"
            "```chart\n"
            f"{json.dumps(_DEFAULT_CHART_PAYLOAD, indent=2)}\n"
            "```\n\n"
            "```python\nprint('keep code blocks')\n```\n\n"
            "```chart\n"
            "{not valid json at all\n"
            "```\n\n"
            "```chart\n"
            f"{json.dumps(second_chart)[:-1]}, }}\n"
            "```\n\n"
            "Closing notes."
        )

        cleaned, blocks = extract_fenced_charts(markdown)

        assert len(blocks) == 2
        assert blocks[0].payload.title == "Monthly Latency"
        assert blocks[1].payload.chart_type == "line"
        assert "Intro paragraph." in cleaned
        assert "```python\nprint('keep code blocks')\n```" in cleaned
        assert "{not valid json at all" in cleaned
        assert "Closing notes." in cleaned

    def test_extract_fenced_charts_no_charts_is_noop(self) -> None:
        """Plain markdown and malformed-only chart blocks return untouched."""
        text = "Just **plain** markdown."
        cleaned, blocks = extract_fenced_charts(text)
        assert cleaned == text
        assert blocks == []

        malformed_only = "Before\n\n```chart\n{bad json\n```\n\nAfter"
        cleaned_bad, blocks_bad = extract_fenced_charts(malformed_only)
        assert cleaned_bad == malformed_only
        assert blocks_bad == []

    def test_sanitize_markdown_images_allows_safe_and_strips_unsafe(self) -> None:
        """Allows https, /assets/, and raster data URIs while stripping unsafe schemes."""
        safe_md = (
            "![OK1](https://cdn.example.com/chart.png) "
            '![OK2](/assets/diagram.webp "Diagram") '
            "![OK3](<HTTPS://example.com/a.jpg>) "
            "![OK4](data:image/png;base64,iVBORw0KGgo=) "
            "![OK5](data:image/jpeg;base64,/9j/4AAQ) "
            "![OK6](data:image/webp;base64,UklGRg==) "
            "![OK7](https://en.wikipedia.org/wiki/Foo_(bar).png)"
        )
        assert sanitize_markdown_images(safe_md) == safe_md

        unsafe_md = (
            "Before "
            "![xss1](javascript:alert(1)) "
            "![xss2](data:text/html;base64,PHNjcmlwdD4=) "
            "![xss3](data:image/svg+xml;base64,PHN2Zz4=) "
            "![xss4](http://insecure.local/a.png) "
            "![xss5](vbscript:msgbox(1)) "
            "![xss6](file:///etc/passwd) "
            "![xss7](/assets/../secret.png) "
            "![safe](https://example.com/ok.png) "
            "After"
        )
        sanitized = sanitize_markdown_images(unsafe_md)
        assert sanitized == "Before        ![safe](https://example.com/ok.png) After"

    def test_build_fallback_choices_is_deterministic_three_chips(self) -> None:
        """Fallback builder always returns 3 deterministic ChoiceItems."""
        code_choices = build_fallback_choices("Write a Python FastAPI endpoint")
        assert isinstance(code_choices, ChoicesBlock)
        assert len(code_choices.payload.items) == 3
        assert [c.id for c in code_choices.payload.items] == ["c1", "c2", "c3"]
        assert code_choices == build_fallback_choices("Write a Python FastAPI endpoint")

        data_choices = build_fallback_choices("Compare latency metrics in a table")
        assert len(data_choices.payload.items) == 3
        assert data_choices.payload.items[0].label == "Visualize as chart"

        general_choices = build_fallback_choices("")
        assert len(general_choices.payload.items) == 3
        assert all(item.prompt for item in general_choices.payload.items)


class TestToolsAndRegistry:
    """Tests for ``render_chart``, ``render_diagram``, ``present_choices``, and registry."""

    def test_get_tool_definitions_exposes_three_canonical_tools(self) -> None:
        """Registry returns Ollama/OpenAI schemas for all 3 rich tools."""
        defs = get_tool_definitions()
        names = [item["function"]["name"] for item in defs]
        assert names == ["render_chart", "render_diagram", "present_choices"]

    def test_execute_tool_render_chart_success_and_stringified_json(self) -> None:
        """``render_chart`` validates MockLLMProvider args and fenced stringified args."""
        res_dict = execute_tool("render_chart", _DEFAULT_CHART_PAYLOAD)
        assert res_dict.success is True
        assert isinstance(res_dict.rich_block, ChartBlock)
        assert res_dict.result["status"] == "ok"
        assert res_dict.result["block_type"] == "chart"

        fenced_str = f"```json\n{json.dumps(_DEFAULT_CHART_PAYLOAD)}\n```"
        res_str = execute_tool("render_chart", fenced_str)
        assert res_str.success is True
        assert res_str.rich_block == res_dict.rich_block

    def test_execute_tool_render_diagram_and_xss_escaping(self) -> None:
        """``render_diagram`` escapes dynamic text and emits only allowlisted SVG tags."""
        res_default = execute_tool("render_diagram", _DEFAULT_DIAGRAM_ARGS)
        assert res_default.success is True
        assert isinstance(res_default.rich_block, ImageBlock)
        assert res_default.rich_block.payload.svg is not None

        xss_args = RenderDiagramArgs(
            title='<script>alert("xss")</script> & Flow',
            subtitle='Sub "quoted" <img src=x onerror=alert(1)>',
            nodes=[
                'Node <script>1</script>',
                'A & B > C "quoted"',
                "Very Long Node Label Exceeding Twenty Two Characters",
            ],
            layout="vertical",
        )
        block = render_diagram(xss_args)
        svg = block.payload.svg or ""

        assert "<script" not in svg.lower()
        assert "<img" not in svg.lower()
        assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in svg
        assert "&lt;img src=x onerror=alert(1)&gt;" in svg
        assert "&amp; Flow" in svg

        # Parse as strict XML to verify no injected elements or event-handler attrs exist.
        root = ET.fromstring(svg)
        parsed_tags = {elem.tag.split("}", 1)[-1] for elem in root.iter()}
        assert parsed_tags <= {"svg", "rect", "line", "polygon", "text"}
        for elem in root.iter():
            assert all(not attr.lower().startswith("on") for attr in elem.attrib)

        tags = set(re.findall(r"</?([a-zA-Z0-9_-]+)", svg))
        assert tags <= {"svg", "rect", "line", "polygon", "text"}

    def test_render_diagram_validates_non_empty_title_and_nodes(self) -> None:
        """Whitespace-only title or nodes list fails Pydantic validation."""
        with pytest.raises(ValidationError):
            RenderDiagramArgs(title="   ", nodes=["A"])
        with pytest.raises(ValidationError):
            RenderDiagramArgs(title="Valid", nodes=["   ", ""])

    def test_execute_tool_present_choices_success(self) -> None:
        """``present_choices`` validates MockLLMProvider items into ChoicesBlock."""
        res = execute_tool("present_choices", _DEFAULT_CHOICES_ARGS)
        assert res.success is True
        assert isinstance(res.rich_block, ChoicesBlock)
        assert res.rich_block.payload == ChoicesPayload.model_validate(_DEFAULT_CHOICES_ARGS)
        assert res.result == {"status": "ok", "block_type": "choices", "count": 3}

    def test_execute_tool_handles_unknown_tool_and_invalid_args_gracefully(self) -> None:
        """Unknown tools, unparseable JSON, and invalid Pydantic args never crash."""
        unknown = execute_tool("nonexistent_tool", {"x": 1})
        assert unknown.success is False
        assert unknown.rich_block is None
        assert "Unknown tool" in unknown.result["error"]

        bad_json = execute_tool("render_chart", "{broken json")
        assert bad_json.success is False
        assert bad_json.rich_block is None
        assert bad_json.result["status"] == "error"

        bad_schema = execute_tool("render_chart", {"chart_type": "invalid", "title": ""})
        assert bad_schema.success is False
        assert bad_schema.rich_block is None
        assert bad_schema.result["status"] == "error"
        assert isinstance(bad_schema.result["details"], list)
        # Ensure details are 100% JSON-serializable for SSE tool_result emission.
        json.dumps(bad_schema.result)

    def test_execute_tool_normalizes_nested_and_drifted_render_chart_args(self) -> None:
        """``render_chart`` repairs nested per-row series payloads and scalar row drift."""
        nested_gemma4_args = {
            "chart_type": "bar",
            "title": "Architectural Trade-Offs",
            "x_key": "Metric",
            "data": [
                {
                    "x_key": "Development Speed",
                    "series": [
                        {"key": "Modular Monolith", "label": "Fast"},
                        {"key": "Event-Driven Microservices", "label": "Slow"},
                    ],
                    "data": [10, 3],
                },
                {
                    "x_key": "Scalability Potential",
                    "series": [
                        {"key": "Modular Monolith", "label": "Moderate"},
                        {"key": "Event-Driven Microservices", "label": "High"},
                    ],
                    "data": [5, 9],
                },
            ],
        }
        nested_res = execute_tool("render_chart", nested_gemma4_args)
        assert nested_res.success is True
        assert isinstance(nested_res.rich_block, ChartBlock)
        assert [s.key for s in nested_res.rich_block.payload.series] == [
            "Modular Monolith",
            "Event-Driven Microservices",
        ]
        assert nested_res.rich_block.payload.data == [
            {
                "Metric": "Development Speed",
                "Modular Monolith": 10,
                "Event-Driven Microservices": 3,
            },
            {
                "Metric": "Scalability Potential",
                "Modular Monolith": 5,
                "Event-Driven Microservices": 9,
            },
        ]

        scalar_drifted = {
            "chart_type": "bar",
            "title": "Latency Drift",
            "x_key": "Cache",
            "series": [{"key": "ms", "label": "Latency (ms)"}],
            "data": [{"x_key": "Redis", "data": "15"}],
        }
        scalar_res = execute_tool("render_chart", scalar_drifted)
        assert scalar_res.success is True
        assert isinstance(scalar_res.rich_block, ChartBlock)
        assert scalar_res.rich_block.payload.data[0]["Cache"] == "Redis"
        assert scalar_res.rich_block.payload.data[0]["ms"] == 15
