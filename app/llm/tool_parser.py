"""Self-healing tool argument parser, Markdown extractors, and fallback builders.

Handles quirks common in smaller local models such as ``gemma4:e2b``:
- Stringified, markdown-fenced, trailing-comma, or single-quoted JSON tool args
- Fenced ```` ```chart ```` blocks embedded directly in Markdown responses
- Potentially unsafe Markdown image URLs (stripping non-allowlisted schemes)
- Deterministic 3-chip ``ChoicesBlock`` fallback when ``present_choices`` is omitted
"""

from __future__ import annotations

import ast
import json
import logging
import re
from typing import Any

from pydantic import ValidationError

from app.llm.chart_normalizer import normalize_chart_arguments
from app.schemas.rich_block import (
    ChartBlock,
    ChartPayload,
    ChoiceItem,
    ChoicesBlock,
    ChoicesPayload,
    is_safe_image_url,
)

logger = logging.getLogger(__name__)
# WHY: Bounding tool-call loops prevents runaway local-model retries while
# still permitting multi-step tool chains (e.g. chart + diagram + choices).
MAX_TOOL_ITERATIONS: int = 3

_FENCED_JSON_RE = re.compile(
    r"```(?:json)?\s*\r?\n?(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_FENCED_CHART_RE = re.compile(
    r"```chart[ \t]*\r?\n(.*?)```",
    re.DOTALL | re.IGNORECASE,
)
_MARKDOWN_IMAGE_RE = re.compile(
    r"!\[([^\]]*)\]\(([^()\r\n]*(?:\([^()\r\n]*\)[^()\r\n]*)*)\)"
)
_MAX_JSON_UNWRAP_DEPTH = 2


class ToolArgumentParseError(ValueError):
    """Raised when raw LLM tool arguments cannot be repaired into a JSON object."""


def _strip_trailing_commas(text: str) -> str:
    """Remove trailing commas before ``}`` or ``]`` outside string literals."""
    out: list[str] = []
    in_string = False
    quote_char = ""
    escaped = False
    length = len(text)

    for idx, ch in enumerate(text):
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote_char:
                in_string = False
            continue

        if ch in ('"', "'"):
            in_string = True
            quote_char = ch
            out.append(ch)
            continue

        if ch == ",":
            lookahead = idx + 1
            while lookahead < length and text[lookahead] in " \t\r\n":
                lookahead += 1
            if lookahead < length and text[lookahead] in ("}", "]"):
                continue

        out.append(ch)

    return "".join(out)


def _extract_first_json_object(text: str) -> str | None:
    """Extract the first brace-balanced ``{...}`` substring outside strings."""
    in_string = False
    quote_char = ""
    escaped = False
    depth = 0
    start_idx: int | None = None

    for idx, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote_char:
                in_string = False
            continue

        if ch in ('"', "'"):
            in_string = True
            quote_char = ch
            continue

        if ch == "{":
            if depth == 0:
                start_idx = idx
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_idx is not None:
                return text[start_idx : idx + 1]

    return None


def _try_parse_dict(candidate: str, *, depth: int = 0) -> dict[str, Any] | None:
    """Attempt strict JSON, comma-repaired JSON, and ``ast.literal_eval`` parsing."""
    if depth > _MAX_JSON_UNWRAP_DEPTH:
        return None

    stripped = candidate.strip()
    if not stripped:
        return None

    for attempt in (stripped, _strip_trailing_commas(stripped)):
        try:
            parsed = json.loads(attempt)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
        # WHY: Local models occasionally double-serialize tool arguments as a
        # JSON string inside a JSON string; unwrap recursively up to depth 2.
        if isinstance(parsed, str):
            unwrapped = _try_parse_dict(parsed, depth=depth + 1)
            if unwrapped is not None:
                return unwrapped

    try:
        literal = ast.literal_eval(stripped)
    except (ValueError, SyntaxError):
        return None
    if isinstance(literal, dict):
        return literal
    return None


def repair_tool_arguments(raw_arguments: dict[str, Any] | str) -> dict[str, Any]:
    """Repair and parse raw LLM tool arguments into a Python ``dict``.

    Supports native dicts, stringified JSON, double-encoded JSON strings,
    markdown-fenced JSON blocks, trailing commas, single-quoted Python dicts,
    and JSON objects surrounded by conversational prose.

    Raises
    ------
    ToolArgumentParseError
        If ``raw_arguments`` cannot be recovered into a JSON object (``dict``).
    """
    if isinstance(raw_arguments, dict):
        return dict(raw_arguments)
    if not isinstance(raw_arguments, str):
        raise ToolArgumentParseError("Tool arguments must be a dict or JSON string")

    stripped = raw_arguments.strip()
    if not stripped:
        raise ToolArgumentParseError("Tool arguments string is empty")

    candidates: list[str] = [stripped]
    fence_match = _FENCED_JSON_RE.search(stripped)
    if fence_match:
        candidates.insert(0, fence_match.group(1).strip())

    for candidate in list(candidates):
        parsed = _try_parse_dict(candidate)
        if parsed is not None:
            return parsed
        extracted = _extract_first_json_object(candidate)
        if extracted and extracted != candidate:
            parsed = _try_parse_dict(extracted)
            if parsed is not None:
                return parsed

    raise ToolArgumentParseError("Unable to repair tool arguments into a JSON object")


def extract_fenced_charts(markdown_text: str) -> tuple[str, list[ChartBlock]]:
    """Extract valid fenced ```` ```chart ```` blocks into canonical ``ChartBlock``s.

    Valid chart blocks are parsed (using ``repair_tool_arguments`` +
    ``ChartPayload``) and stripped from ``markdown_text`` so the UI renders
    interactive Recharts components instead of raw JSON. Malformed blocks are
    left intact in ``markdown_text`` as a safe fallback without raising.
    """
    if not markdown_text or "```" not in markdown_text:
        return markdown_text, []

    charts: list[ChartBlock] = []
    parts: list[str] = []
    last_idx = 0

    for match in _FENCED_CHART_RE.finditer(markdown_text):
        parts.append(markdown_text[last_idx : match.start()])
        raw_body = match.group(1)
        try:
            parsed_args = normalize_chart_arguments(repair_tool_arguments(raw_body))
            payload = ChartPayload.model_validate(parsed_args)
            charts.append(ChartBlock(payload=payload))
        except (ToolArgumentParseError, ValidationError) as exc:
            # WHY: Preserve malformed fenced blocks as plain Markdown rather
            # than dropping user-visible output or crashing the response stream.
            logger.warning("Preserving malformed fenced chart block as Markdown: %s", exc)
            parts.append(match.group(0))
        last_idx = match.end()

    parts.append(markdown_text[last_idx:])
    if not charts:
        return markdown_text, []

    cleaned = re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()
    logger.info("Extracted fenced chart blocks count=%s", len(charts))
    return cleaned, charts


def _extract_markdown_image_url(raw_target: str) -> str:
    """Extract the URL token from a Markdown image ``(...)`` target."""
    target = raw_target.strip()
    if target.startswith("<"):
        end_angle = target.find(">")
        if end_angle != -1:
            return target[1:end_angle].strip()
    # Split optional Markdown title (e.g. `https://example.com/a.png "caption"`).
    return target.split(maxsplit=1)[0] if target else ""


def sanitize_markdown_images(markdown_text: str) -> str:
    """Validate Markdown image URLs and strip unsafe schemes from text.

    Allows only ``https://``, ``/assets/``, and raster
    ``data:image/(png|jpeg|webp);base64,...`` URIs via ``is_safe_image_url``.
    Unsafe images (such as ``javascript:``, ``http://``, ``data:text/html``,
    or ``data:image/svg+xml``) are removed completely.
    """
    if not markdown_text or "![" not in markdown_text:
        return markdown_text

    def _replace_match(match: re.Match[str]) -> str:
        url = _extract_markdown_image_url(match.group(2))
        if is_safe_image_url(url):
            return match.group(0)
        logger.warning("Stripped unsafe Markdown image URL scheme")
        return ""

    return _MARKDOWN_IMAGE_RE.sub(_replace_match, markdown_text)


def build_fallback_choices(user_prompt: str, assistant_text: str = "") -> ChoicesBlock:
    """Build a deterministic 3-chip ``ChoicesBlock`` when the model omits choices.

    Parameters
    ----------
    user_prompt:
        The user's message that initiated the turn.
    assistant_text:
        Optional assistant Markdown output used to tailor follow-up suggestions.
    """
    collapsed_prompt = " ".join(user_prompt.split())
    topic = collapsed_prompt[:48].rstrip(" .,!?:;")
    combined_lower = f"{collapsed_prompt} {assistant_text}".lower()

    if any(kw in combined_lower for kw in ("code", "python", "sql", "api", "fastapi")):
        items = [
            ChoiceItem(
                id="c1",
                label="Walk through example",
                prompt=(
                    f"Show a concrete step-by-step code example for: {topic}."
                    if topic
                    else "Show a concrete step-by-step code example."
                ),
            ),
            ChoiceItem(
                id="c2",
                label="Edge cases & tests",
                prompt="List the key edge cases and how to unit test them.",
            ),
            ChoiceItem(
                id="c3",
                label="Trade-offs summary",
                prompt="Summarize the main architectural trade-offs and alternatives.",
            ),
        ]
    elif any(kw in combined_lower for kw in ("chart", "metric", "latency", "data", "table")):
        items = [
            ChoiceItem(
                id="c1",
                label="Visualize as chart",
                prompt="Visualize the key metrics from this response as a bar chart.",
            ),
            ChoiceItem(
                id="c2",
                label="Compare alternatives",
                prompt="Compare the main options in a concise markdown table.",
            ),
            ChoiceItem(
                id="c3",
                label="Key takeaways",
                prompt="Summarize the top three actionable takeaways.",
            ),
        ]
    else:
        items = [
            ChoiceItem(
                id="c1",
                label="Go deeper",
                prompt=(
                    f"Explain the most important details of '{topic}' in more depth."
                    if topic
                    else "Explain the most important details in more depth."
                ),
            ),
            ChoiceItem(
                id="c2",
                label="Practical example",
                prompt="Provide a concrete, real-world example illustrating this.",
            ),
            ChoiceItem(
                id="c3",
                label="Next steps",
                prompt="What are the recommended next steps to apply this?",
            ),
        ]

    return ChoicesBlock(payload=ChoicesPayload(items=items))
